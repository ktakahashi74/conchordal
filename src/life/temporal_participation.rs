//! Intrinsic pace, acoustic cadence, and memory of executed actions.

#[cfg(feature = "research")]
#[path = "temporal_participation/comparison/active.rs"]
mod comparison;
#[cfg(not(feature = "research"))]
#[path = "temporal_participation/comparison/inactive.rs"]
mod comparison;

#[cfg(all(test, feature = "research"))]
use comparison::{BodyFootprint, CandidateTerms, FootprintState};
use comparison::{CandidateTrace, DecisionComparison, FootprintTrace, OnsetComparison};
#[cfg(feature = "research")]
pub(crate) use comparison::{FootprintTracker, ParticipationDecision};

use crate::core::temporal_expectation::{OwnSoundHistory, TemporalForecast};
use crate::core::temporal_history::AuditoryHistorySnapshot;
use crate::life::arrival_cost::ArrivalContext;
#[cfg(all(test, feature = "research"))]
use crate::life::arrival_cost::ArrivalEvidence;
#[cfg(all(test, feature = "research"))]
use crate::life::onset_footprint as footprint;
use crate::life::sound::ToneAdsr;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use std::collections::VecDeque;

const CONTEXT_DELAY_SEC: f64 = 0.08;

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub(crate) struct ParticipationContextPrediction {
    pub(crate) external_energy_footprint:
        Option<crate::core::temporal_expectation::ExternalEnergyFootprint>,
    pub(crate) onset_frame: u64,
    pub(crate) forecast_observed_frame: u64,
    pub(crate) decision_external_history: Option<AuditoryHistorySnapshot>,
    pub(crate) energy_prediction_model: &'static str,
    pub(crate) target_start_frames: [u64; 2],
    pub(crate) target_end_frames: [u64; 2],
    pub(crate) pred_external_band_energy: [[f32; 3]; 2],
    /// I11-1 §4.6 state vocabulary; `none` marks the unconfigured legacy path.
    pub(crate) footprint_source: &'static str,
    pub(crate) footprint_bins: u8,
    pub(crate) footprint_truncated: bool,
    /// I11-1 §4.8: the delay of the record this decision used is their difference.
    pub(crate) footprint_requested_at: Option<u64>,
    pub(crate) footprint_received_at: Option<u64>,
    pub(crate) reference_cost: f32,
    pub(crate) selected_cost: f32,
    pub(crate) selected_offset: i8,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub(crate) struct ParticipationContextUpdate {
    #[serde(flatten)]
    pub(crate) prediction: ParticipationContextPrediction,
    pub(crate) observed_through_frame: u64,
    pub(crate) status: &'static str,
    pub(crate) perc_external_band_energy: Option<[[f32; 3]; 2]>,
    pub(crate) perc_memory_external_band_energy: Option<[[f32; 3]; 2]>,
}

#[cfg(test)]
#[path = "temporal_participation_assay.rs"]
mod acoustic_assay;

struct DecisionFootprint {
    points: [(f64, f32); 64],
    footprint_bins: u8,
    footprint_source: &'static str,
    footprint_truncated: bool,
    span_frames: u64,
    footprint_trace: FootprintTrace,
    own_total: f32,
    overlap_norm: f32,
}

/// Candidate (research words `move_along` and `gather_moves`): the moving body that
/// the composer gives a Voice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MovingBody {
    /// How much the body keeps moving on its own, from 0 to 1.
    pub(crate) sway: f32,
    /// How surely the Voice keeps a moved pitch for a turn at which more of the body
    /// arrives, from 0 to 1. At zero every turn sounds a moved pitch.
    pub(crate) gather: f32,
}

/// A Voice's own moving body. Every such Voice has the same kind of body and attacks
/// with the part that moves nearest its own pace.
struct OwnBody {
    meter: crate::core::body_meter::BodyMeter,
    /// The part it attacks with.
    part: usize,
    /// Whether that part moves and gives the Voice its turns.
    leads: bool,
    /// The latest shared attack that it took in, and the latest whose size it took in.
    heard: Option<u64>,
    sized: Option<u64>,
    /// How surely it keeps a moved pitch for a turn at which more of it arrives.
    gather: f64,
    /// Draws for keeping a moved pitch for a later turn.
    rng: SmallRng,
    /// When the Voice last took or skipped a turn.
    turned: Option<f64>,
}

/// An offline observation of the part that gives a Voice its turns.
#[cfg(feature = "research")]
#[derive(Debug, serde::Serialize)]
pub(crate) struct VoiceBodySample {
    voice_id: u64,
    part: usize,
    hz: f64,
    moving: bool,
    turns: u64,
    due_frame: f64,
    last_onset: Option<u64>,
    arriving: Option<f64>,
}

pub(crate) struct TemporalParticipation {
    pub(super) rhythm: super::rhythm_follower::RhythmFollower,
    body: Option<OwnBody>,
    steady: bool,
    fs: f64,
    intrinsic_period_frames: f64,
    period_frames: f64,
    last_reference_frame: Option<u64>,
    due_frame: f64,
    planned: Option<(f64, Option<ParticipationContextPrediction>)>,
    pending_contexts: VecDeque<ParticipationContextPrediction>,
    memory: Option<[[f32; 3]; 2]>,
    last_onset: Option<u64>,
    coupling: f32,
    own_band_energy: [f32; 3],
    overlap_sensitivity: f32,
    flow_depth: f32,
    cluster_remaining: u8,
    skipped_cycles: u32,
    sound_hold_sec: f32,
    sound_adsr: Option<ToneAdsr>,
    comparison: OnsetComparison,
    rng: SmallRng,
}

impl TemporalParticipation {
    #[cfg(test)]
    pub(crate) fn rng_clock_state_for_test(&self) -> String {
        format!(
            "{:?}",
            (
                &self.rng,
                self.due_frame,
                self.last_onset,
                self.last_reference_frame,
                self.cluster_remaining,
                self.skipped_cycles
            )
        )
    }

    pub(crate) fn new(
        fs: u32,
        base_rate_hz: f32,
        coupling: f32,
        start: u64,
        seed: u64,
        hop_frames: u64,
    ) -> Self {
        assert!(fs > 0 && base_rate_hz.is_finite() && base_rate_hz > 0.0);
        let window = (fs as f64 / 100.0).round().max(1.0) as u64;
        let min_onset =
            (fs as f64 / crate::life::phonation_engine::MAX_ONSET_RATE_HZ as f64).ceil() as u64;
        // A hop can schedule all its onsets before any resulting audio is observed.
        let pending_span = hop_frames + (CONTEXT_DELAY_SEC * fs as f64).ceil() as u64 + 2 * window;
        let pending_capacity = pending_span.div_ceil(min_onset) as usize + 1;
        let period = fs as f64 / base_rate_hz as f64;
        let mut rng = SmallRng::seed_from_u64(seed);
        Self {
            rhythm: Default::default(),
            body: None,
            steady: false,
            fs: fs as f64,
            intrinsic_period_frames: period,
            period_frames: period,
            last_reference_frame: None,
            due_frame: start as f64 + rng.random_range(0.0..1.0) * period,
            planned: None,
            pending_contexts: VecDeque::with_capacity(pending_capacity),
            memory: None,
            last_onset: None,
            coupling: coupling.clamp(0.0, 1.0),
            own_band_energy: [0.0; 3],
            overlap_sensitivity: 0.0,
            flow_depth: 0.0,
            cluster_remaining: 0,
            skipped_cycles: 0,
            sound_hold_sec: 0.08,
            sound_adsr: None,
            comparison: Default::default(),
            rng,
        }
    }

    /// How far around the body's own time an attack may be chosen.
    fn reach(&self) -> f64 {
        let near = (0.2 * self.period_frames).min(0.06 * self.fs);
        // A part that moves has already been placed by the heard attacks.
        if self.body.as_ref().is_some_and(|b| b.leads) {
            return near;
        }
        self.rhythm.reach(self.period_frames).unwrap_or(near)
    }

    /// Give the Voice a moving body, or take it away.
    pub(crate) fn set_body(&mut self, body: Option<MovingBody>, seed: u64) {
        use crate::core::body_meter::{Body, BodyMeter};
        self.body = body.map(|body| {
            let sway = f64::from(body.sway);
            let meter = BodyMeter::new(self.fs as usize, Body::human()).swaying(sway);
            OwnBody {
                part: meter.part_near(self.fs / self.intrinsic_period_frames),
                meter,
                leads: false,
                heard: None,
                sized: None,
                gather: f64::from(body.gather).clamp(0.0, 1.0),
                // Domain separation is reproducibility bookkeeping, not a musical weight.
                rng: SmallRng::seed_from_u64(seed ^ 0xB0D7_4D4F_5645_5321),
                turned: None,
            }
        });
    }

    #[cfg(feature = "research")]
    pub(crate) fn body_sample(
        &self,
        voice_id: u64,
        turns: u64,
        now_sec: f64,
    ) -> Option<VoiceBodySample> {
        let body = self.body.as_ref()?;
        let part = body.meter.parts()[body.part];
        Some(VoiceBodySample {
            voice_id,
            part: body.part,
            hz: part.hz,
            moving: part.tuned() && part.motion >= crate::core::body_meter::STILL,
            turns,
            due_frame: self.due_frame,
            last_onset: self.last_onset,
            arriving: self
                .last_onset
                .filter(|&at| at >= (now_sec * self.fs).round() as u64)
                .map(|tick| {
                    body.meter
                        .arriving(body.part, tick as f64 + self.rhythm.lag())
                }),
        })
    }

    pub(crate) fn recall_attacks(
        &mut self,
        shared: &crate::core::attack_rhythm::AttackRhythm,
        start: u64,
        hop: u64,
    ) {
        let Some(body) = &mut self.body else { return };
        let span = (crate::core::body_meter::MEMORY_SEC * self.fs).round() as u64;
        let mut attacks = shared
            .recent
            .iter()
            .copied()
            .skip_while(|(tick, _)| *tick < start.saturating_sub(span))
            .peekable();
        if let Some(&(first, _)) = attacks.peek().filter(|(tick, _)| *tick < start) {
            // Between attacks the parts carry one another at the ordinary hop rate.
            for remaining in (0..=(start - first) / hop).rev() {
                let now = start - remaining * hop;
                while let Some((tick, size)) = attacks.next_if(|(tick, _)| *tick < now) {
                    body.meter.observe(tick);
                    if let Some(size) = size {
                        body.meter.weigh_attack(tick, f64::from(size));
                    }
                }
                body.meter.advance(now);
            }
        }
        // Resume the live stream without counting its latest observations twice.
        body.heard = shared.last();
        body.sized = shared.sized().map(|(tick, _)| tick);
    }

    /// While moving, enter on the arrival itself, even after a deferred turn.
    /// A still part may yield to the private clock only after the first turn.
    pub(crate) fn prepare_body_entry(&mut self, now: u64, end: u64, had_turn: bool) -> bool {
        if !self.body_moves(now) {
            if !had_turn {
                self.advance_past_missed_turns(now);
            }
            return had_turn;
        }
        if self.planned.is_none() {
            self.turn_with_body(now);
            if self.due_frame >= end as f64 {
                return false;
            }
            self.planned = Some((self.due_frame, None));
            self.rhythm.planned();
        }
        true
    }

    fn body_moves(&mut self, now: u64) -> bool {
        let Some(body) = &mut self.body else {
            return false;
        };
        body.meter.advance(now);
        let moving = body.meter.next_arrival(body.part, now as f64).is_some();
        // Drop the other clock's plan on a switch, not a rounded arrival at the hop edge.
        if moving != body.leads {
            self.planned = None;
        }
        if !moving {
            body.leads = false;
        }
        moving
    }

    fn advance_past_missed_turns(&mut self, now: u64) {
        if self.due_frame < now as f64 {
            let missed = ((now as f64 - self.due_frame) / self.period_frames).ceil();
            self.due_frame += missed * self.period_frames;
        }
    }

    /// Whether the Voice keeps a moved pitch for a later turn: the less of its body
    /// arrives with this one, the more often. Never without a body.
    pub(crate) fn body_holds(&mut self, tick: u64) -> bool {
        let heard = tick as f64 + self.rhythm.lag();
        let Some(body) = (self.body.as_mut()).filter(|b| b.gather > 0.0 && b.leads) else {
            return false;
        };
        let with = body.meter.arriving(body.part, heard).min(1.0);
        body.rng.random::<f64>() < body.gather * (1.0 - with)
    }

    /// While the part it attacks with moves, the Voice's turn comes when that part
    /// arrives, and its cycle is that part's.
    fn turn_with_body(&mut self, now: u64) {
        if self.steady || self.flow_depth > 0.0 {
            return;
        }
        let Some(body) = &mut self.body else { return };
        body.meter.advance(now);
        // The Voice is heard later than it acts, and the body moves with what is heard.
        let lag = self.rhythm.lag();
        let free = (body.turned).map_or(now as f64, |t| t + 0.5 * self.period_frames);
        let after = free.max(now as f64) + lag;
        let arrival = body.meter.next_arrival(body.part, after);
        body.leads = arrival.is_some();
        if let Some((arrives, period)) = arrival {
            let shortest = self.fs / crate::life::phonation_engine::MAX_ONSET_RATE_HZ as f64;
            self.period_frames = period.max(shortest);
            self.due_frame = arrives - lag;
        }
    }

    pub(crate) fn needs_forecast(&self, now: u64, end: u64) -> bool {
        // A plan that may still change needs a current forecast.
        let settled = !self.rhythm.active()
            && self
                .planned
                .is_some_and(|(at, _)| (at.round() as u64) >= now);
        self.coupling > 0.0 && !settled && self.due_frame - (end as f64) < self.reach()
    }

    #[cfg(test)]
    pub(crate) fn opportunity(&self, now: u64) -> Option<super::action_candidates::Opportunity> {
        use super::action_candidates::{Opportunity, OpportunityBasis};
        let (at, basis) = match self.planned {
            Some((at, _)) => (at, OpportunityBasis::ParticipationPlanned),
            None => (self.due_frame, OpportunityBasis::ParticipationDue),
        };
        // Stale state must be advanced by the real policy, never by this observer.
        (at.is_finite() && at >= 0.0 && at.round() < u64::MAX as f64)
            .then_some(at.round() as u64)
            .filter(|at| *at >= now)
            .map(|at| Opportunity {
                issued_at: now,
                at,
                basis,
            })
    }

    #[cfg(test)]
    pub(crate) fn intrinsic_due_for_selected(&self, tick: u64) -> Option<u64> {
        let (planned, _) = self.planned?;
        (planned.round() as u64 == tick
            && self.due_frame.is_finite()
            && self.due_frame >= 0.0
            && self.due_frame.round() < u64::MAX as f64)
            .then_some(self.due_frame.round() as u64)
    }

    pub(crate) fn set_sound_duration(&mut self, hold_sec: f32, adsr: Option<ToneAdsr>) {
        self.sound_hold_sec = hold_sec.max(1.0 / self.fs as f32);
        self.sound_adsr = adsr;
    }

    /// Periodic participation follows recurrence; renewal keeps its intrinsic scale.
    pub(crate) fn update_reference(&mut self, now: u64, forecast: Option<&TemporalForecast>) {
        if self.steady || self.coupling == 0.0 || self.flow_depth > 0.0 || self.planned.is_some() {
            return;
        }
        let forecast = forecast.filter(|f| f.contrast_at(now as f64).is_some());
        let frame = forecast.map_or(now, TemporalForecast::observed_frame);
        if self.last_reference_frame.is_some_and(|last| frame <= last) {
            return;
        }
        let elapsed = self
            .last_reference_frame
            .map_or(self.intrinsic_period_frames, |last| {
                frame.saturating_sub(last) as f64
            });
        self.last_reference_frame = Some(frame);
        let (target, support) = forecast
            .and_then(|f| f.period_reference((self.intrinsic_period_frames / self.fs) as f32))
            .map_or((self.intrinsic_period_frames, 1.0), |(sec, support)| {
                (sec as f64 * self.fs, support as f64)
            });
        let alpha = -(-elapsed * self.coupling as f64 * support
            / (2.0 * self.intrinsic_period_frames))
            .exp_m1();
        let previous = self.period_frames;
        self.period_frames += alpha * (target - previous);
        self.period_frames = self
            .period_frames
            .max(self.fs / crate::life::phonation_engine::MAX_ONSET_RATE_HZ as f64);
        // Rescale remaining cycle time; there is no common phase to reset toward.
        if self.due_frame >= now as f64 {
            self.due_frame =
                now as f64 + (self.due_frame - now as f64) * self.period_frames / previous;
        }
    }

    /// Positive sensitivity avoids energetic overlap; negative explicitly seeks it.
    pub(crate) fn set_overlap(&mut self, sensitivity: f32, own_band_energy: [f32; 3]) {
        assert!(own_band_energy.iter().all(|e| e.is_finite() && *e >= 0.0));
        assert!(sensitivity.is_finite());
        self.overlap_sensitivity = sensitivity.clamp(-1.0, 1.0);
        self.own_band_energy = own_band_energy;
    }

    fn footprint_proxy_gain(&self, age: f32, duration: f32, release: f32) -> f32 {
        let (fs, hold_sec, adsr) = (self.fs, self.sound_hold_sec, self.sound_adsr);

        adsr.map_or(1.0, |a| {
            let attack = a.attack_sec.max(1.0 / fs as f32).min(hold_sec);
            let before_release = if age < attack {
                age / attack
            } else if a.decay_sec > 0.0 {
                a.sustain_level
                    + (1.0 - a.sustain_level) * (-6.908 * (age - attack) / a.decay_sec).exp()
            } else {
                a.sustain_level
            };
            before_release
                * if age < hold_sec {
                    1.0
                } else {
                    ((duration - age) / release.max(1e-12)).clamp(0.0, 1.0)
                }
        })
    }

    fn decision_footprint(&self, now: u64) -> DecisionFootprint {
        // Integrate the planned hold and release. This is an envelope proxy;
        // the acoustic body and render modulator can add their own decay.
        let release = self.sound_adsr.map_or(0.0, |a| a.release_sec.max(0.0));
        let duration = self.sound_hold_sec + release;
        // One buffer serves both shapes; the configured path uses its first 16 slots.
        let mut points = [(0.0f64, 0.0f32); 64];
        let (
            footprint_bins,
            footprint_source,
            footprint_truncated,
            span_frames,
            footprint_d_samples,
        ) = self
            .comparison
            .fill_footprint(self, &mut points, now, duration, release)
            .unwrap_or_else(|| {
                for (i, point) in points.iter_mut().enumerate() {
                    let age = (i as f32 + 0.5) * duration / 64.0;
                    let gain = self.footprint_proxy_gain(age, duration, release);
                    *point = (age as f64 * self.fs, gain * gain);
                }
                (
                    64u8,
                    "none",
                    false,
                    (f64::from(duration) * self.fs).ceil() as u64,
                    f64::from(duration) * self.fs,
                )
            });
        let footprint = &points[..footprint_bins as usize];
        let own_total: f32 = self.own_band_energy.iter().sum();
        let footprint_mass: f32 = footprint.iter().map(|(_, power)| power).sum();
        DecisionFootprint {
            points,
            footprint_bins,
            footprint_source,
            footprint_truncated,
            span_frames,
            footprint_trace: FootprintTrace::new(footprint_d_samples),
            own_total,
            overlap_norm: (own_total * footprint_mass).max(1e-12),
        }
    }

    fn candidate_grid(&self, width: f64, earliest: f64) -> [Option<f64>; 23] {
        if self.steady {
            let mut candidates = [None; 23];
            candidates[2] = Some(self.due_frame);
            candidates
        } else {
            std::array::from_fn(|index| {
                let offset = index as i32 - 2;
                let shift = if offset < 0 {
                    offset as f64 * width / 2.0
                } else {
                    offset as f64 * self.period_frames / 20.0
                };
                let at = if offset == 0 {
                    self.due_frame.max(earliest)
                } else {
                    self.due_frame + shift
                };
                if at < earliest { None } else { Some(at) }
            })
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_candidate(
        &self,
        at: f64,
        index: usize,
        offset: i8,
        width: f64,
        onset_allowed: bool,
        forecast: Option<&TemporalForecast>,
        decision: &mut DecisionComparison<'_>,
        footprint: &DecisionFootprint,
    ) -> (f32, Option<ParticipationContextPrediction>, f32) {
        let displacement = (at - self.due_frame) / self.period_frames;
        let (footprint_requested_at, footprint_received_at) = self.comparison.footprint_clocks();
        let context = forecast.and_then(|f| {
            let onset = at.round() as u64;
            let (start, end, present) = f.energy_window_after(onset)?;
            let (after_start, after_end, after) =
                f.energy_window_after(onset + (CONTEXT_DELAY_SEC * self.fs).round() as u64)?;
            Some(ParticipationContextPrediction {
                external_energy_footprint: None,
                onset_frame: onset,
                forecast_observed_frame: f.observed_frame(),
                decision_external_history: f.observed_history,
                energy_prediction_model: f.energy_prediction_model,
                target_start_frames: [start, after_start],
                target_end_frames: [end, after_end],
                pred_external_band_energy: [present, after],
                footprint_source: footprint.footprint_source,
                footprint_bins: footprint.footprint_bins,
                footprint_truncated: footprint.footprint_truncated,
                footprint_requested_at,
                footprint_received_at,
                reference_cost: 0.0,
                selected_cost: 0.0,
                selected_offset: 0,
            })
        });
        let mut cost = (displacement * displacement) as f32;
        let mut trace: CandidateTrace = Default::default();
        if onset_allowed && let (Some(memory), Some(context)) = (self.memory, context) {
            let predicted = context.pred_external_band_energy;
            let a_mass: f32 = memory.iter().flatten().sum();
            let b_mass: f32 = predicted.iter().flatten().sum();
            // Squared Hellinger distance between energy shapes, not confidence.
            // Observed silence has its own context rather than a uniform spectrum.
            let distance = if a_mass <= 1e-12 || b_mass <= 1e-12 {
                u8::from((a_mass > 1e-12) != (b_mass > 1e-12)) as f32
            } else {
                0.5 * memory
                    .iter()
                    .flatten()
                    .zip(predicted.iter().flatten())
                    .map(|(a, b)| ((a / a_mass).sqrt() - (b / b_mass).sqrt()).powi(2))
                    .sum::<f32>()
            };
            cost += self.coupling * distance;
            trace.distance(distance);
        }
        if onset_allowed
            && self.overlap_sensitivity != 0.0
            && let Some(forecast) = forecast
        {
            let mut overlap = 0.0;
            let points = footprint.points[..footprint.footprint_bins as usize].iter();
            for (k, point) in points.enumerate() {
                let &(delay, power) = point;
                if let Some(energy) = forecast.sustained_energy_at(at + delay) {
                    trace.energy(k, energy, decision.tracing());
                    for (own, other) in self.own_band_energy.into_iter().zip(energy) {
                        let own = own * power;
                        overlap += own * other / (own + other + 1e-12);
                    }
                }
            }
            // The caller forecasts the observed external waveform's energy.
            cost +=
                self.coupling * 6.0 * self.overlap_sensitivity * overlap / footprint.overlap_norm;
            trace.overlap(overlap);
        }
        if onset_allowed {
            cost -= self.rhythm.value(at);
        }
        let cost_without_arrival = cost;
        let (arrival_probability, arrival_cost) = decision.arrival_cost(at, width, self.coupling);
        if let Some(term) = arrival_cost {
            cost += term;
        }
        decision.record_candidate(
            index,
            offset,
            at,
            displacement,
            context,
            trace,
            arrival_probability,
            arrival_cost,
            cost,
        );
        (cost, context, cost_without_arrival)
    }

    /// Selecting a candidate does not establish that it was sounded.
    #[cfg(test)]
    pub(crate) fn candidate(
        &mut self,
        now: u64,
        end: u64,
        onset_allowed: bool,
        forecast: Option<&TemporalForecast>,
        arrival: Option<&ArrivalContext<'_>>,
    ) -> Option<u64> {
        self.candidate_with_adoption(now, end, onset_allowed, forecast, arrival, None)
    }

    #[cfg(test)]
    pub(crate) fn candidate_with_adoption(
        &mut self,
        now: u64,
        end: u64,
        onset_allowed: bool,
        forecast: Option<&TemporalForecast>,
        arrival: Option<&ArrivalContext<'_>>,
        adoption: Option<u64>,
    ) -> Option<u64> {
        self.candidate_with_shape(now, end, onset_allowed, forecast, arrival, adoption, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn candidate_with_shape(
        &mut self,
        now: u64,
        end: u64,
        onset_allowed: bool,
        forecast: Option<&TemporalForecast>,
        arrival: Option<&ArrivalContext<'_>>,
        mut adoption: Option<u64>,
        mut shape: Option<&mut super::shape_policy::ShapePolicy>,
    ) -> Option<u64> {
        if end <= now {
            return None;
        }
        if let Some((planned, _)) = self.planned
            && (planned.round() as u64) < now
        {
            self.planned = None;
            self.due_frame = planned + self.period_frames;
        }
        if let Some((planned, _)) = self.planned
            && self.rhythm.reconsiders(planned, end, self.fs)
        {
            self.planned = None;
        }
        while self.planned.is_none() {
            self.advance_past_missed_turns(now);
            self.turn_with_body(now);
            let width = self.reach();
            if self.due_frame - end as f64 >= width {
                return None;
            }
            let mut best = self.due_frame;
            let mut best_context = None;
            let mut best_cost = f32::INFINITY;
            let mut best_offset: i8 = 0;
            let mut best_cost_without_arrival = f32::INFINITY;
            let mut minimum_cost_without_arrival = f32::INFINITY;
            let mut reference_cost = f32::INFINITY;
            // Missing forecast coverage must not make an unscored candidate cheaper.
            let forecast = forecast.filter(|f| {
                f.energy_window_after((self.due_frame - width).max(now as f64).round() as u64)
                    .is_some()
                    && f.energy_window_after(
                        (self.due_frame + self.period_frames).round() as u64
                            + (CONTEXT_DELAY_SEC * self.fs).round() as u64,
                    )
                    .is_some()
            });
            let footprint = self.decision_footprint(now);
            let own_total = footprint.own_total;
            let earliest = self.last_onset.map_or(now as f64, |last| {
                (last as f64
                    + (self.fs / crate::life::phonation_engine::MAX_ONSET_RATE_HZ as f64).ceil())
                .max(now as f64)
            });
            let earliest = match (self.rhythm.active(), self.last_onset) {
                (true, Some(last)) => earliest.max(last as f64 + width),
                _ => earliest,
            };
            // Legality advances by whole bodily cycles rather than moving the private phase.
            if self.steady && self.due_frame < earliest {
                let missed = ((earliest - self.due_frame) / self.period_frames).ceil();
                self.due_frame += missed * self.period_frames;
                continue;
            }
            let candidate_at = self.candidate_grid(width, earliest);
            let mut decision = DecisionComparison::new(
                self,
                now,
                width,
                earliest,
                onset_allowed,
                &footprint,
                forecast,
                arrival,
                &candidate_at,
            );
            // Fix candidate clocks before selecting a common group set.
            let extra = adoption
                .take()
                .filter(|_| !self.steady)
                .map(|at| at as f64)
                .filter(|at| {
                    *at >= earliest
                        && *at >= self.due_frame - width
                        && *at <= self.due_frame + self.period_frames
                });
            // Following a rhythm, an attack stays within reach and may take its peaks.
            let last = self.due_frame.max(earliest) + width;
            let limit = if self.rhythm.active() {
                last
            } else {
                f64::INFINITY
            };
            let peaks = self
                .rhythm
                .peaks((self.due_frame - width).max(earliest), last);
            for (index, at) in candidate_at
                .into_iter()
                .enumerate()
                .chain(extra.map(|at| (23, Some(at))))
                .filter(|(_, at)| at.is_none_or(|at| at <= limit))
                .chain(peaks.map(|at| (24, Some(at))))
            {
                let Some(at) = at else { continue };
                let offset = index as i8 - 2;
                if decision.rejects_adoption(index, at, width, &candidate_at) {
                    continue;
                }
                let (cost, context, cost_without_arrival) = self.evaluate_candidate(
                    at,
                    index,
                    offset,
                    width,
                    onset_allowed,
                    forecast,
                    &mut decision,
                    &footprint,
                );
                minimum_cost_without_arrival =
                    minimum_cost_without_arrival.min(cost_without_arrival);
                if offset == 0 {
                    reference_cost = cost;
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_cost_without_arrival = cost_without_arrival;
                    best = at;
                    best_context = context;
                    best_offset = offset;
                }
            }
            // Skipping is a participation decision, not an executed sound or a reward.
            // Its increasing cost prevents energetic overlap from prescribing silence.
            if onset_allowed
                && forecast.is_some()
                && own_total > 1e-12
                && self.overlap_sensitivity > 0.0
                && minimum_cost_without_arrival > 1.0 + self.skipped_cycles as f32
            {
                self.comparison.record_decision(
                    decision,
                    true,
                    reference_cost,
                    (best_offset, best, best_cost),
                    (best_cost_without_arrival, minimum_cost_without_arrival),
                );
                if let Some(shape) = shape.as_deref_mut() {
                    shape.propose(super::shape_policy::Shape::Connect, now, false);
                }
                self.skipped_cycles = self.skipped_cycles.saturating_add(1);
                if let Some(body) = &mut self.body {
                    body.turned = Some(self.due_frame);
                }
                self.due_frame += self.next_interval();
                continue;
            }
            if let (Some(context), Some(forecast)) = (&mut best_context, forecast) {
                context.reference_cost = reference_cost;
                context.selected_cost = best_cost;
                context.selected_offset = best_offset;
                context.external_energy_footprint = Some(
                    forecast.external_footprint(
                        [
                            context.onset_frame,
                            context.onset_frame.saturating_add(footprint.span_frames),
                        ],
                        forecast
                            .observed_frame()
                            .saturating_add((4. * self.fs) as u64),
                    ),
                );
            }
            self.comparison.record_decision(
                decision,
                false,
                reference_cost,
                (best_offset, best, best_cost),
                (best_cost_without_arrival, minimum_cost_without_arrival),
            );
            if let Some(shape) = shape.as_deref_mut() {
                shape.propose(super::shape_policy::Shape::Base, now, false);
                shape.veto_plan =
                    shape.state == super::shape_policy::Shape::Connect && shape.has_tone;
            }
            self.planned = Some((best, best_context));
            self.rhythm.planned();
        }
        let (planned, _) = self.planned?;
        let onset = planned.round() as u64;
        if onset >= end {
            return None;
        }
        Some(onset.max(now))
    }

    pub(crate) fn articulation_persistence_planned(&self) -> bool {
        self.planned.is_some()
    }

    pub(crate) fn register_initial_hold(&mut self, at: u64) {
        self.last_onset = Some(at);
    }

    #[cfg(test)]
    pub(crate) fn period_frames(&self) -> f64 {
        self.period_frames
    }

    pub(crate) fn set_flow_depth(&mut self, depth: f32) {
        self.flow_depth = depth.clamp(0.0, 1.0);
        if self.flow_depth > 0.0 {
            // Keep pending actions; only subsequent renewal intervals change scale.
            self.period_frames = self.intrinsic_period_frames;
            self.last_reference_frame = None;
        }
    }

    pub(crate) fn listen_for_rhythm(
        &mut self,
        heard: Option<&super::rhythm_follower::HeardRhythm>,
    ) {
        self.rhythm.listen(heard, self.last_onset, self.fs);
        if let (Some(body), Some(attack)) = (&mut self.body, self.rhythm.heard())
            && body.heard != Some(attack)
        {
            body.heard = Some(attack);
            body.meter.observe(attack);
        }
        if let (Some(body), Some((attack, size))) = (&mut self.body, self.rhythm.sized())
            && body.sized != Some(attack)
        {
            body.sized = Some(attack);
            body.meter.weigh_attack(attack, f64::from(size));
        }
    }

    pub(crate) fn set_steady(&mut self, enabled: bool) {
        self.steady = enabled && self.flow_depth == 0.0;
        if self.steady {
            self.period_frames = self.intrinsic_period_frames;
            self.last_reference_frame = None;
        }
    }

    pub(crate) fn resolve(&mut self, tick: u64, sounded: bool) {
        let (planned, context) = self
            .planned
            .take()
            .expect("resolve requires a selected candidate");
        assert_eq!(
            planned.round() as u64,
            tick,
            "resolve must match the selected onset"
        );
        let onset = tick;
        if let Some(body) = &mut self.body {
            body.turned = Some(planned);
        }
        if sounded {
            self.skipped_cycles = 0;
            // A chosen delay changes participation, not the body's tempo prior.
            self.last_onset = Some(onset);
            if let Some(context) = context {
                assert!(
                    self.pending_contexts.len() < self.pending_contexts.capacity(),
                    "context backlog exceeds the configured hop and onset rate"
                );
                self.pending_contexts.push_back(context);
            }
        }
        // A shared rhythm moves this attack, not the body's own time.
        let from = if self.rhythm.active() {
            self.due_frame
        } else {
            planned
        };
        self.due_frame = from + self.next_interval();
    }

    pub(crate) fn observe_context(
        &mut self,
        own: &OwnSoundHistory,
        mut emit: impl FnMut(ParticipationContextUpdate),
    ) {
        let observed_through_frame = own.observed_through_frame();
        while self
            .pending_contexts
            .front()
            .is_some_and(|p| p.target_end_frames[1] <= observed_through_frame)
        {
            let prediction = self.pending_contexts.pop_front().unwrap();
            let observed = own
                .observed_external_energy(
                    prediction.target_start_frames[0],
                    prediction.target_end_frames[0],
                )
                .zip(own.observed_external_energy(
                    prediction.target_start_frames[1],
                    prediction.target_end_frames[1],
                ))
                .map(|(present, after)| [present, after]);
            if let Some(context) = observed {
                match &mut self.memory {
                    Some(memory) => {
                        for (m, c) in memory
                            .iter_mut()
                            .flatten()
                            .zip(context.into_iter().flatten())
                        {
                            *m += 0.1 * (c - *m);
                        }
                    }
                    None => self.memory = Some(context),
                }
            }
            emit(ParticipationContextUpdate {
                prediction,
                observed_through_frame,
                status: if observed.is_some() {
                    "observed"
                } else {
                    "outside_observed_history"
                },
                perc_external_band_energy: observed,
                perc_memory_external_band_energy: self.memory,
            });
        }
    }

    fn next_interval(&mut self) -> f64 {
        let interval = if self.flow_depth > 0.0 {
            crate::life::phonation_engine::OnsetRule::flow_next_ioi(
                (self.fs / self.period_frames) as f32,
                self.flow_depth,
                &mut self.cluster_remaining,
                &mut self.rng,
            ) as f64
                * self.fs
        } else {
            self.period_frames
        };
        interval.max(1.0)
    }

    #[cfg(test)]
    pub(crate) fn advance(
        &mut self,
        now: u64,
        end: u64,
        allowed: bool,
        forecast: Option<&TemporalForecast>,
    ) -> Option<u64> {
        if self.needs_forecast(now, end) {
            self.update_reference(now, forecast);
        }
        let tick = self.candidate(now, end, allowed, forecast, None)?;
        self.resolve(tick, allowed);
        allowed.then_some(tick)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn listening_returns_to_an_arrival_before_the_private_turn() {
        let mut shared = crate::core::attack_rhythm::tests::heard([]);
        shared
            .recent
            .extend((0..16).map(|i| (i * 24_000, Some(0.5))));
        let mut voice = TemporalParticipation::new(48_000, 0.8, 0.5, 0, 3, 512);
        voice.set_body(
            Some(MovingBody {
                sway: 1.0,
                gather: 1.0,
            }),
            3,
        );
        let now = 8 * 48_000;
        voice.recall_attacks(&shared, now, 512);
        // The part is moving again before the previously planned private turn.
        let pending = now + 100;
        voice.planned = Some((pending as f64, None));
        let end = now + 2 * 48_000;
        assert!(voice.prepare_body_entry(now, end, true));
        let entry = voice.candidate(now, end, true, None, None).unwrap();
        assert_ne!(entry, pending);
        let body = voice.body.as_ref().unwrap();
        let (arrival, _) = body.meter.next_arrival(body.part, now as f64).unwrap();
        assert_eq!(entry, arrival.round() as u64);
    }

    #[test]
    fn only_recent_attacks_can_start_a_new_body() {
        let mut shared = crate::core::attack_rhythm::tests::heard([]);
        shared
            .recent
            .extend((0..16).map(|i| (i * 24_000, Some(0.5))));
        let mut voice = TemporalParticipation::new(48_000, 0.8, 0.5, 0, 3, 512);
        let moving = |voice: &mut TemporalParticipation, seconds| {
            voice.set_body(
                Some(MovingBody {
                    sway: 1.0,
                    gather: 1.0,
                }),
                3,
            );
            let now = seconds * 48_000_u64;
            voice.recall_attacks(&shared, now, 512);
            voice.body_moves(now)
        };
        assert!(moving(&mut voice, 8_u64));
        assert!(!moving(&mut voice, 30_u64));
        assert!(
            voice
                .body
                .as_ref()
                .unwrap()
                .meter
                .parts()
                .iter()
                .all(|p| !p.tuned())
        );
    }

    #[cfg(feature = "research")]
    mod research {
        use super::*;

        #[test]
        fn steady_preserves_private_grid_with_one_candidate_and_no_adoption_offer() {
            for fs in [48_000, 48_001] {
                for rate in [(1.0 / 2.128) as f32, 2.0, 200.0] {
                    let mut policy = TemporalParticipation::new(fs, rate, 0.8, 0, 21, 512);
                    policy.set_steady(true);
                    policy.set_onset_comparison(Some(Default::default()));
                    policy.set_decision_trace(true);
                    let origin = policy.due_frame;
                    let period = f64::from(fs) / f64::from(rate);
                    let mut now = 0;
                    let mut grid_cycle = 0;
                    for cycle in 0..64 {
                        policy.update_reference(now, None);
                        let due = policy.due_frame;
                        let earliest = policy.last_onset.map_or(now, |last| {
                            now.max(last + (f64::from(fs) / 200.0).ceil() as u64)
                        });
                        while origin + f64::from(grid_cycle) * period < earliest as f64 {
                            grid_cycle += 1;
                        }
                        let tick = policy
                            .candidate_with_adoption(
                                now,
                                now + 10 * u64::from(fs),
                                true,
                                None,
                                None,
                                Some(due.round() as u64 + 1),
                            )
                            .unwrap();
                        assert_eq!(
                            tick,
                            (origin + f64::from(grid_cycle) * period).round() as u64
                        );
                        let decision = policy.drain_decisions().next().unwrap();
                        assert_eq!(decision.candidates.iter().flatten().count(), 1);
                        assert_eq!(decision.selected_offset, 0);
                        assert!(decision.selected_at >= due);
                        let last = policy.last_onset;
                        let contexts = policy.pending_contexts.len();
                        let sounded = cycle % 2 == 0;
                        policy.resolve(tick, sounded);
                        if sounded {
                            assert_eq!(policy.last_onset, Some(tick));
                        } else {
                            assert_eq!(policy.last_onset, last);
                            assert_eq!(policy.pending_contexts.len(), contexts);
                        }
                        assert_eq!(policy.period_frames, period);
                        assert!(policy.memory.is_none());
                        now = tick + 1;
                        grid_cycle += 1;
                    }
                }
            }
        }

        #[test]
        fn steady_accounts_for_cost_skips_and_legality_without_arrival_changing_sound() {
            use crate::config::TemporalOnsetComparisonConfig;
            let snapshot = crate::life::arrival_cost::tests::fixture();
            let arrival = ArrivalContext::new(ArrivalEvidence {
                snapshot: &snapshot,
                self_group: None,
                self_group_state: "binding_absent",
                binding: None,
                habitat_routed: true,
                body_record: None,
                owner: (0, 0, None),
            });
            let occupied = TemporalForecast::energy_fixture(48_000, 0, |_| [10.0, 0.0, 0.0]);
            for coupling in [0.0, 0.8] {
                let mut reference = None;
                for arrival_weight in [None, Some(0.0), Some(4.0)] {
                    let mut policy = TemporalParticipation::new(48_000, 2.0, coupling, 0, 21, 512);
                    policy.set_steady(true);
                    policy.due_frame = 24_000.0;
                    policy.set_overlap(0.8, [1.0, 0.0, 0.0]);
                    policy.set_onset_comparison(Some(TemporalOnsetComparisonConfig {
                        arrival: true,
                        arrival_weight,
                        ..Default::default()
                    }));
                    policy.set_decision_trace(true);
                    let mut sounded = 0;
                    let mut skipped = 0;
                    let mut suppressed = 0;
                    let mut ticks = Vec::new();
                    for cycle in 1..=5 {
                        let now = cycle * 24_000;
                        let allowed = cycle != 4;
                        if let Some(tick) =
                            policy.candidate(now, now + 1, allowed, Some(&occupied), Some(&arrival))
                        {
                            assert_eq!(tick, now);
                            policy.resolve(tick, allowed);
                            if allowed {
                                sounded += 1;
                                ticks.push(tick);
                            } else {
                                suppressed += 1;
                            }
                        }
                        for decision in policy.drain_decisions() {
                            assert_eq!(decision.candidates.iter().flatten().count(), 1);
                            assert_eq!(decision.selected_offset, 0);
                            skipped += usize::from(decision.skipped);
                        }
                    }
                    assert_eq!(5, sounded + skipped + suppressed);
                    assert_eq!(policy.pending_contexts.len(), sounded);
                    assert_eq!(policy.due_frame, 144_000.0);
                    if coupling == 0.0 {
                        assert_eq!(skipped, 0);
                    } else {
                        assert!(skipped > 0);
                    }
                    let outcome = (ticks, sounded, skipped, suppressed);
                    if let Some(reference) = &reference {
                        assert_eq!(&outcome, reference);
                    }
                    reference = Some(outcome);
                }
            }

            // Even an expired reservation and the maximum-rate guard advance whole cycles.
            let mut policy = TemporalParticipation::new(48_001, 200.0, 0.0, 0, 21, 512);
            policy.set_steady(true);
            policy.due_frame = 0.0;
            policy.last_onset = Some(0);
            let period = policy.period_frames;
            let tick = policy.candidate(0, 1000, true, None, None).unwrap();
            assert_eq!(tick, (2.0 * period).round() as u64);
            let next = policy.candidate(1000, 2000, true, None, None).unwrap();
            assert_eq!(next, (5.0 * period).round() as u64);
            assert!(policy.memory.is_none() && policy.pending_contexts.is_empty());
        }

        #[test]
        fn omitted_arrival_weight_uses_unit_cost_and_disabled_weights_are_inert() {
            use crate::config::TemporalOnsetComparisonConfig;
            let omitted: TemporalOnsetComparisonConfig =
                toml::from_str("footprint = \"proxy\"\narrival = true\n").unwrap();
            let snapshot = crate::life::arrival_cost::tests::fixture();
            let context = ArrivalContext::new(ArrivalEvidence {
                snapshot: &snapshot,
                self_group: None,
                self_group_state: "binding_absent",
                binding: None,
                habitat_routed: true,
                body_record: None,
                owner: (0, 0, None),
            });
            let mut choices = Vec::new();
            for arrival in [true, false] {
                let mut costs = Vec::new();
                for weight in [None, Some(1.0), Some(4.0)] {
                    let mut policy = TemporalParticipation::new(48_000, 2.0, 1.0, 0, 17, 48_000);
                    policy.due_frame = 24_000.0;
                    policy.set_onset_comparison(Some(TemporalOnsetComparisonConfig {
                        arrival,
                        arrival_weight: weight,
                        ..omitted
                    }));
                    policy.set_decision_trace(true);
                    choices.push(policy.candidate(0, 60_000, true, None, Some(&context)));
                    let decision = policy.drain_decisions().next().unwrap();
                    if arrival && weight.is_none() {
                        assert_eq!(decision.arrival_weight, Some(1.0));
                        assert_eq!(decision.candidates[2].unwrap().cost, 1.0);
                    }
                    costs.push(
                        decision
                            .candidates
                            .map(|candidate| candidate.map(|c| c.cost.to_bits())),
                    );
                }
                assert_eq!(costs[0], costs[1]);
                if !arrival {
                    assert_eq!(costs[0], costs[2]);
                }
            }
            assert_eq!(choices[..3], [Some(26_400); 3]);
            assert_eq!(choices[3..], [Some(24_000); 3]);
        }

        #[test]
        fn arrival_moves_choice_but_missing_group_remains_unknown() {
            use crate::config::{FootprintSource, TemporalOnsetComparisonConfig};
            let comparison = TemporalOnsetComparisonConfig {
                footprint: FootprintSource::Proxy,
                arrival: true,
                arrival_weight: Some(4.0),
            };
            let snapshot = crate::life::arrival_cost::tests::fixture();
            let context = ArrivalContext::new(ArrivalEvidence {
                snapshot: &snapshot,
                self_group: None,
                self_group_state: "binding_absent",
                binding: None,
                habitat_routed: true,
                body_record: None,
                owner: (0, 0, None),
            });
            let mut policy = TemporalParticipation::new(48_000, 2.0, 1.0, 0, 17, 48_000);
            policy.due_frame = 24_000.0;
            policy.set_onset_comparison(Some(comparison));
            policy.set_decision_trace(true);
            assert_eq!(
                policy.candidate(0, 60_000, true, None, Some(&context)),
                Some(26_400)
            );
            let decision = policy.drain_decisions().next().unwrap();
            assert_eq!(decision.arrival_state, Some("known"));
            assert_eq!(decision.arrival_self_group_state, Some("binding_absent"));
            assert_eq!(decision.arrival_groups, Some(1));
            assert_eq!(
                decision.candidates[2].unwrap().arrival_probability,
                Some(0.0)
            );
            assert_eq!(
                decision.candidates[4].unwrap().arrival_probability,
                Some(1.0)
            );

            let mut unknown = TemporalParticipation::new(48_000, 2.0, 1.0, 0, 17, 48_000);
            unknown.due_frame = 24_000.0;
            unknown.set_onset_comparison(Some(comparison));
            unknown.set_decision_trace(true);
            assert_eq!(unknown.candidate(0, 60_000, true, None, None), Some(24_000));
            let decision = unknown.drain_decisions().next().unwrap();
            assert_eq!(decision.arrival_state, Some("no_snapshot"));
            assert_eq!(decision.candidates[2].unwrap().arrival_probability, None);
        }

        #[test]
        fn skip_uses_minimum_base_cost_even_when_arrival_selects_expensive_candidate() {
            use crate::config::{FootprintSource, TemporalOnsetComparisonConfig};
            let mut snapshot = crate::life::arrival_cost::tests::fixture();
            snapshot.period.as_mut().unwrap().groups[0]
                .as_mut()
                .unwrap()
                .arrival
                .as_mut()
                .unwrap()
                .next_at = 49_920.;
            let context = ArrivalContext::new(ArrivalEvidence {
                snapshot: &snapshot,
                self_group: None,
                self_group_state: "binding_absent",
                binding: None,
                habitat_routed: true,
                body_record: None,
                owner: (0, 0, None),
            });
            let forecast = TemporalForecast::energy_fixture(48_000, 0, |_| [0.01; 3]);
            let mut policy = TemporalParticipation::new(48_000, 2.0, 1.0, 0, 17, 48_000);
            policy.due_frame = 24_000.0;
            policy.set_overlap(1.0, [1.0; 3]);
            policy.set_onset_comparison(Some(TemporalOnsetComparisonConfig {
                footprint: FootprintSource::Proxy,
                arrival: true,
                arrival_weight: Some(4.0),
            }));
            policy.set_decision_trace(true);
            assert_eq!(
                policy.candidate(0, 60_000, true, Some(&forecast), Some(&context)),
                Some(48_000)
            );
            let decision = policy.drain_decisions().next().unwrap();
            assert!(!decision.skipped);
            assert!(decision.selected_cost_without_arrival.unwrap() > 1.0);
            assert!(decision.minimum_cost_without_arrival.unwrap() < 1.0);
        }

        #[test]
        fn bounded_proxy_footprint_scores_sixteen_bins() {
            use crate::config::{FootprintSource, TemporalOnsetComparisonConfig};
            let forecast = bounded_forecast();
            let config = TemporalOnsetComparisonConfig {
                footprint: FootprintSource::Proxy,
                ..Default::default()
            };
            let mut policy = bounded_policy(Some(config));
            let tick = policy
                .candidate(0, 1200, true, Some(&forecast), None)
                .unwrap();
            let mut repeat = bounded_policy(Some(config));
            assert_eq!(
                repeat.candidate(0, 1200, true, Some(&forecast), None),
                Some(tick)
            );

            let (at, context) = policy.planned.unwrap();
            let context = context.unwrap();
            assert_eq!(context.footprint_bins, 16);
            assert_eq!(context.footprint_source, "proxy(setting)");
            assert!(!context.footprint_truncated);
            assert_eq!(context.onset_frame, tick);

            let mut mass = 0.0f32;
            let mut overlap = 0.0f32;
            for k in 0..16 {
                let (delay, power) = bounded_proxy_power(k, bounded_proxy_span());
                mass += power;
                if let Some(energy) = forecast.sustained_energy_at(at + delay) {
                    for (own, other) in BOUNDED_OWN.into_iter().zip(energy) {
                        let own = own * power;
                        overlap += own * other / (own + other + 1e-12);
                    }
                }
            }
            let displacement = (at - policy.due_frame) / policy.period_frames;
            let own_total: f32 = BOUNDED_OWN.iter().sum();
            let expected = (displacement * displacement) as f32
                + 6.0 * 0.8 * overlap / (own_total * mass).max(1e-12);
            assert!(
                (context.selected_cost - expected).abs() <= 1e-6 * expected.abs().max(1.0),
                "selected cost {} vs recomputed {expected}",
                context.selected_cost
            );
            assert!(context.reference_cost.is_finite());

            // The unconfigured path keeps the 64-point proxy and reports it as such.
            let mut legacy = bounded_policy(None);
            legacy
                .candidate(0, 1200, true, Some(&forecast), None)
                .unwrap();
            let legacy = legacy.planned.unwrap().1.unwrap();
            assert_eq!(legacy.footprint_bins, 64);
            assert_eq!(legacy.footprint_source, "none");
            assert!(!legacy.footprint_truncated);
        }

        #[test]
        fn body_footprint_replaces_proxy_power_and_reports_its_source() {
            use crate::config::{FootprintSource, TemporalOnsetComparisonConfig};
            let forecast = bounded_forecast();
            let config = TemporalOnsetComparisonConfig {
                footprint: FootprintSource::Body,
                ..Default::default()
            };
            let mut absent = bounded_policy(Some(config));
            absent.set_body_footprint(None);
            absent
                .candidate(0, 1200, true, Some(&forecast), None)
                .unwrap();
            let absent_context = absent.planned.unwrap().1.unwrap();
            assert_eq!(absent_context.footprint_source, "proxy(absent)");
            assert_eq!(absent_context.footprint_bins, 16);

            let mut body = bounded_policy(Some(config));
            body.set_body_footprint(Some(BodyFootprint {
                identity: footprint::Identity {
                    source_id: 0,
                    body_generation: 0,
                    recipe_hash: [0; 32],
                },
                d_samples: 300,
                power: [0.0; 16],
                truncated: false,
                state: FootprintState::Body,
                requested_at: 0,
                received_at: 0,
            }));
            body.candidate(0, 1200, true, Some(&forecast), None)
                .unwrap();
            let (at, context) = body.planned.unwrap();
            let context = context.unwrap();
            assert_eq!(context.footprint_source, "body");
            assert_eq!(context.footprint_bins, 16);
            assert!(!context.footprint_truncated);
            // Silent power removes the overlap term, leaving the displacement alone.
            assert_eq!(at, body.due_frame);
            assert_eq!(context.selected_offset, 0);
            assert_eq!(context.selected_cost, 0.0);
            assert_eq!(context.reference_cost, 0.0);
        }

        #[test]
        fn a_traced_decision_restates_the_selection_it_made() {
            let forecast = bounded_forecast();
            let recipe = bounded_recipe(220.0);
            let identity = footprint::Identity::new(3, 1, &recipe);
            let power: [f64; 16] = std::array::from_fn(|k| 1.0 - k as f64 / 32.0);
            let mut tracker = FootprintTracker::default();
            tracker.hop(identity, 10, &recipe, |_| true);
            tracker.receive(&bounded_record(
                identity,
                footprint::State::Body,
                power,
                300,
            ));

            let mut policy = bounded_policy(Some(bounded_body_config()));
            policy.set_body_footprint(tracker.selected());
            policy.set_current_identity(tracker.identity());
            policy.set_decision_trace(true);
            policy
                .candidate(100, 1300, true, Some(&forecast), None)
                .unwrap();
            let (at, context) = policy.planned.unwrap();
            let context = context.unwrap();
            let decisions: Vec<_> = policy.drain_decisions().collect();
            assert_eq!(decisions.len(), 1);
            let decision = &decisions[0];
            assert!(!decision.skipped);
            assert_eq!(decision.selected_at, at);
            assert_eq!(decision.selected_offset, context.selected_offset);
            assert_eq!(decision.selected_cost, context.selected_cost);
            assert_eq!(decision.reference_cost, context.reference_cost);
            assert_eq!(decision.footprint_source, "body");
            assert_eq!(decision.footprint_identity, Some(identity));
            assert_eq!(decision.current_identity, Some(identity));
            assert_eq!(decision.footprint_received_at, Some(80));
            assert_eq!(decision.footprint_d_samples, 300.0);
            assert_eq!(decision.footprint_power, power.map(|p| p as f32));
            // The selection is the first minimum in grid order, and offset 0 is the reference.
            let scored: Vec<_> = decision.candidates.iter().flatten().collect();
            assert!(scored.iter().all(|c| c.overlap.is_some()));
            let best = scored
                .iter()
                .fold(None::<&&CandidateTerms>, |best, c| match best {
                    Some(b) if b.cost <= c.cost => Some(b),
                    _ => Some(c),
                })
                .unwrap();
            assert_eq!(best.offset, decision.selected_offset);
            assert_eq!(best.cost, decision.selected_cost);
            let reference = scored.iter().find(|c| c.offset == 0).unwrap();
            assert_eq!(reference.cost, decision.reference_cost);
            assert_eq!(reference.at, decision.due_frame.max(decision.earliest));

            // Untraced, or on the unconfigured path, nothing is kept.
            let mut quiet = bounded_policy(Some(bounded_body_config()));
            quiet
                .candidate(100, 1300, true, Some(&forecast), None)
                .unwrap();
            assert_eq!(quiet.drain_decisions().count(), 0);
            let mut legacy = bounded_policy(None);
            legacy.set_decision_trace(true);
            legacy
                .candidate(100, 1300, true, Some(&forecast), None)
                .unwrap();
            assert_eq!(legacy.drain_decisions().count(), 0);
        }

        #[test]
        fn a_dropped_reply_releases_the_request_and_the_next_hop_resends_it() {
            let recipe = bounded_recipe(220.0);
            let identity = footprint::Identity::new(13, 1, &recipe);
            let other = footprint::Identity::new(13, 1, &bounded_recipe(330.0));
            let mut tracker = FootprintTracker::default();
            let mut sent = 0;
            assert!(!tracker.hop(identity, 10, &recipe, |_| {
                sent += 1;
                true
            }));
            // An outstanding request is not repeated.
            assert!(!tracker.hop(identity, 20, &recipe, |_| {
                sent += 1;
                true
            }));
            assert_eq!(sent, 1);
            // Only the identity the Voice is waiting for is released, once.
            assert!(!tracker.release(other));
            assert!(tracker.release(identity));
            assert!(!tracker.release(identity));
            // The next hop resends it and reports the resend.
            assert!(tracker.hop(identity, 30, &recipe, |_| {
                sent += 1;
                true
            }));
            assert_eq!(sent, 2);
            assert_eq!(tracker.selected(), None);
        }

        #[test]
        fn footprint_state_walks_from_absent_through_body_and_stale_back_to_body() {
            let forecast = bounded_forecast();
            let (first, second) = (bounded_recipe(220.0), bounded_recipe(220.0001));
            let (id_a, id_b) = (
                footprint::Identity::new(3, 1, &first),
                footprint::Identity::new(3, 1, &second),
            );
            assert_ne!(id_a, id_b);
            let power_a: [f64; 16] = std::array::from_fn(|k| 1.0 - k as f64 / 32.0);
            let power_b: [f64; 16] = std::array::from_fn(|k| (k as f64 + 1.0) / 16.0);
            let span = 240;
            let mut tracker = FootprintTracker::default();

            // Nothing has returned yet: the proxy carries the decision.
            let mut sent = Vec::new();
            assert!(!tracker.hop(id_a, 10, &first, |request| {
                sent.push(request.identity);
                true
            }));
            assert_eq!(sent, vec![id_a]);
            let (_, _, _, absent) = bounded_decision(&tracker, &forecast);
            assert_eq!(absent.footprint_source, "proxy(absent)");
            assert_eq!(absent.footprint_requested_at, None);
            assert_eq!(absent.footprint_received_at, None);

            // The record for the current identity supplies the powers themselves.
            let record_a = bounded_record(id_a, footprint::State::Body, power_a, span);
            assert!(!tracker.receive(&record_a));
            let (at, due, period, body) = bounded_decision(&tracker, &forecast);
            assert_eq!(body.footprint_source, "body");
            assert_eq!(body.footprint_bins, 16);
            assert_eq!(body.footprint_requested_at, Some(40));
            assert_eq!(body.footprint_received_at, Some(80));
            let expected = bounded_expected_cost(
                at,
                due,
                period,
                std::array::from_fn(|k| ((k as f64 + 0.5) * span as f64 / 16.0, power_a[k] as f32)),
                &forecast,
            );
            assert!(
                (body.selected_cost - expected).abs() <= 1e-6 * expected.abs().max(1.0),
                "selected cost {} vs recomputed {expected}",
                body.selected_cost
            );

            // A new recipe expires the record; only its span survives into the proxy.
            assert!(!tracker.hop(id_b, 200, &second, |_| true));
            let (at, due, period, stale) = bounded_decision(&tracker, &forecast);
            assert_eq!(stale.footprint_source, "proxy(stale)");
            let expected = bounded_expected_cost(
                at,
                due,
                period,
                std::array::from_fn(|k| bounded_proxy_power(k, span as f64)),
                &forecast,
            );
            assert!(
                (stale.selected_cost - expected).abs() <= 1e-6 * expected.abs().max(1.0),
                "selected cost {} vs recomputed {expected}",
                stale.selected_cost
            );

            let record_b = bounded_record(id_b, footprint::State::Body, power_b, span);
            assert!(!tracker.receive(&record_b));
            let (at, due, period, body) = bounded_decision(&tracker, &forecast);
            assert_eq!(body.footprint_source, "body");
            let expected = bounded_expected_cost(
                at,
                due,
                period,
                std::array::from_fn(|k| ((k as f64 + 0.5) * span as f64 / 16.0, power_b[k] as f32)),
                &forecast,
            );
            assert!(
                (body.selected_cost - expected).abs() <= 1e-6 * expected.abs().max(1.0),
                "selected cost {} vs recomputed {expected}",
                body.selected_cost
            );
        }

        #[test]
        fn a_superseded_request_is_discarded_and_resent_with_the_current_identity() {
            let (first, second) = (bounded_recipe(220.0), bounded_recipe(330.0));
            let (id_a, id_b) = (
                footprint::Identity::new(5, 2, &first),
                footprint::Identity::new(5, 2, &second),
            );
            let mut tracker = FootprintTracker::default();
            assert!(!tracker.hop(id_a, 10, &first, |_| true));
            // One outstanding request per Voice: the new identity waits for the reply.
            assert!(!tracker.hop(id_b, 20, &second, |_| panic!("second outstanding request")));
            let record_a = bounded_record(id_a, footprint::State::Body, [0.5; 16], 240);
            assert!(
                tracker.receive(&record_a),
                "superseded records are discarded"
            );
            assert_eq!(tracker.selected(), None);

            let mut sent = Vec::new();
            assert!(!tracker.hop(id_b, 30, &second, |request| {
                sent.push(request.identity);
                true
            }));
            assert_eq!(sent, vec![id_b]);
            let record_b = bounded_record(id_b, footprint::State::Body, [0.25; 16], 480);
            assert!(!tracker.receive(&record_b));
            let held = tracker.selected().unwrap();
            assert_eq!(held.state, FootprintState::Body);
            assert_eq!(held.d_samples, 480);
            assert_eq!(held.power, [0.25; 16]);
        }

        #[test]
        fn a_refused_request_is_resent_and_its_record_arrives_at_the_draining_hop() {
            use crate::life::onset_footprint::Worker;
            let recipe = bounded_recipe(220.0);
            let identity = footprint::Identity::new(7, 4, &recipe);
            let mut tracker = FootprintTracker::default();

            // A closed queue stands in for a full one: the refusal is counted, not held.
            let mut refusing = Worker::new();
            refusing.finish();
            assert!(!tracker.hop(identity, 10, &recipe, |request| {
                refusing.request_footprint(request)
            }));
            assert_eq!(refusing.stats.footprint_requested, 0);
            assert_eq!(refusing.stats.footprint_dropped, 1);

            let mut worker = Worker::new();
            assert!(
                tracker.hop(identity, 20, &recipe, |request| worker
                    .request_footprint(request)),
                "the next hop re-sends the refused identity"
            );
            worker.finish();
            assert_eq!(worker.stats.footprint_requested, 1);
            assert_eq!(worker.stats.footprint_completed, 1);
            // I11-1 §5.3: a record is stamped with the hop that drained it, never a later one.
            let records: Vec<_> = worker.drain_footprints(600).collect();
            assert_eq!(records.len(), 1);
            assert_eq!(records[0].received_at, Some(600));
            assert_eq!(records[0].identity, identity);
            assert!(!tracker.receive(&records[0]));
            let held = tracker.selected().unwrap();
            assert_eq!(held.state, FootprintState::Body);
            assert_eq!(held.received_at, 600);
            assert!(held.d_samples > 0);
        }

        #[test]
        fn an_unsupported_record_falls_back_to_the_proxy_and_a_silent_body_does_not() {
            let forecast = bounded_forecast();
            let recipe = bounded_recipe(220.0);
            let identity = footprint::Identity::new(9, 1, &recipe);
            let mut tracker = FootprintTracker::default();
            assert!(!tracker.hop(identity, 10, &recipe, |_| true));
            let unsupported = bounded_record(
                identity,
                footprint::State::Unsupported("coherent"),
                [0.0; 16],
                240,
            );
            assert!(!tracker.receive(&unsupported));
            let (at, due, period, context) = bounded_decision(&tracker, &forecast);
            assert_eq!(context.footprint_source, "proxy(unsupported)");
            // An unsupported record lends no span either; the duration proxy stands in.
            let expected = bounded_expected_cost(
                at,
                due,
                period,
                std::array::from_fn(|k| bounded_proxy_power(k, bounded_proxy_span())),
                &forecast,
            );
            assert!(
                (context.selected_cost - expected).abs() <= 1e-6 * expected.abs().max(1.0),
                "selected cost {} vs recomputed {expected}",
                context.selected_cost
            );

            // Known silence is a body record: no overlap term, only the displacement.
            let mut silent = FootprintTracker::default();
            assert!(!silent.hop(identity, 10, &recipe, |_| true));
            assert!(!silent.receive(&bounded_record(
                identity,
                footprint::State::BodySilent,
                [0.0; 16],
                240,
            )));
            let (at, due, _, context) = bounded_decision(&silent, &forecast);
            assert_eq!(context.footprint_source, "body");
            assert_eq!(at, due);
            assert_eq!(context.selected_cost, 0.0);
        }

        #[test]
        fn a_reservation_keeps_the_footprint_state_it_was_selected_with() {
            let forecast = bounded_forecast();
            let recipe = bounded_recipe(220.0);
            let identity = footprint::Identity::new(11, 1, &recipe);
            let mut policy = bounded_policy(Some(bounded_body_config()));
            policy.set_body_footprint(None);
            let planned = policy
                .candidate(100, 1300, true, Some(&forecast), None)
                .unwrap();
            assert_eq!(
                policy.planned.unwrap().1.unwrap().footprint_source,
                "proxy(absent)"
            );

            // I11-1 §4.8: a record that arrives after the reservation waits for the next cycle.
            let mut tracker = FootprintTracker::default();
            assert!(!tracker.hop(identity, 10, &recipe, |_| true));
            assert!(!tracker.receive(&bounded_record(
                identity,
                footprint::State::Body,
                [1.0; 16],
                240,
            )));
            policy.set_body_footprint(tracker.selected());
            assert_eq!(
                policy.candidate(100, 1300, true, Some(&forecast), None),
                Some(planned)
            );
            let context = policy.planned.unwrap().1.unwrap();
            assert_eq!(context.footprint_source, "proxy(absent)");
            assert_eq!(context.footprint_requested_at, None);
        }
    }

    use super::*;

    #[test]
    fn intrinsic_rate_keeps_bodily_scale_while_acoustic_recurrence_adapts_period() {
        let fs = 48_000;
        let mut observer =
            crate::core::temporal_expectation::AcousticTemporalExpectation::new(fs).unwrap();
        for hop in 0..2000 {
            let now = hop * 480;
            let audio: [f32; 480] = std::array::from_fn(|i| {
                let age = ((now + i) % 28_800) as f32 / fs as f32;
                0.5 * (std::f32::consts::TAU * 180. * age).sin() * (-age / 0.012).exp()
            });
            observer.process(now as u64, &audio, |_| {});
        }
        let forecast = observer.forecast().unwrap();
        for rate in [(1.0 / 2.128) as f32, 2.0] {
            let t0 = fs as f64 / f64::from(rate);
            let mut policy = TemporalParticipation::new(fs, rate, 0.8, 0, 21, 512);
            let other = TemporalParticipation::new(fs, rate, 0.8, 0, 22, 512);
            assert_eq!(policy.intrinsic_period_frames, t0);
            assert_ne!(policy.due_frame, other.due_frame);
            assert!((0.0..t0).contains(&policy.due_frame));
            let reference = forecast.period_reference((t0 / fs as f64) as f32).unwrap();
            policy.update_reference(20 * fs as u64, Some(&forecast));
            assert_eq!(policy.intrinsic_period_frames, t0);
            assert_ne!(policy.period_frames, t0);
            assert!((policy.period_frames - t0) * (f64::from(reference.0) * fs as f64 - t0) > 0.);
            let tick = policy
                .candidate(20 * fs as u64, 30 * fs as u64, true, None, None)
                .unwrap();
            let plan = policy.planned.map(|p| p.0);
            policy.update_reference(20 * fs as u64 + 512, Some(&forecast));
            assert_eq!(policy.planned.map(|p| p.0), plan);
            policy.resolve(tick, true);
            assert_eq!(policy.intrinsic_period_frames, t0);

            let mut steady = TemporalParticipation::new(fs, rate, 0.8, 0, 21, 512);
            steady.set_steady(true);
            let due = steady.due_frame;
            steady.update_reference(20 * fs as u64, Some(&forecast));
            assert_eq!(steady.period_frames, t0);
            assert_eq!(steady.due_frame, due);

            let mut flow = TemporalParticipation::new(fs, rate, 0.05, 0, 21, 512);
            flow.set_flow_depth(0.65);
            flow.update_reference(20 * fs as u64, Some(&forecast));
            assert_eq!(flow.period_frames, t0);
            let mut intervals = Vec::new();
            let mut previous = 0;
            for _ in 0..12 {
                let tick = flow
                    .candidate(previous, previous + 10 * fs as u64, true, None, None)
                    .unwrap();
                flow.resolve(tick, true);
                intervals.push(flow.due_frame - tick as f64);
                previous = tick + 1;
            }
            assert!(intervals.windows(2).any(|w| w[0] != w[1]));
            assert_eq!(flow.intrinsic_period_frames, t0);
        }
    }
    use crate::core::temporal_expectation::AcousticTemporalExpectation;

    #[cfg(feature = "research")]
    const BOUNDED_FS: u32 = 1000;
    #[cfg(feature = "research")]
    const BOUNDED_OWN: [f32; 3] = [1.0, 0.5, 0.25];
    #[cfg(feature = "research")]
    const BOUNDED_ADSR: ToneAdsr = ToneAdsr {
        attack_sec: 0.01,
        decay_sec: 0.05,
        sustain_level: 0.6,
        release_sec: 0.1,
    };
    #[cfg(feature = "research")]
    const BOUNDED_HOLD_SEC: f32 = 0.2;

    #[cfg(feature = "research")]
    fn bounded_policy(
        comparison: Option<crate::config::TemporalOnsetComparisonConfig>,
    ) -> TemporalParticipation {
        let mut policy = TemporalParticipation::new(BOUNDED_FS, 2.0, 1.0, 0, 17, 1000);
        policy.set_overlap(0.8, BOUNDED_OWN);
        policy.set_sound_duration(BOUNDED_HOLD_SEC, Some(BOUNDED_ADSR));
        policy.set_onset_comparison(comparison);
        policy
    }

    #[cfg(feature = "research")]
    fn bounded_forecast() -> TemporalForecast {
        TemporalForecast::energy_fixture(BOUNDED_FS, 0, |t| {
            let pulse = 0.02 * (1.0 + (t * 4.0 * std::f64::consts::PI).sin()) as f32;
            [pulse, 0.5 * pulse, 0.25 * pulse]
        })
    }

    /// Independent restatement of the registered 16-point proxy (I11-1 §4.2, §4.3).
    #[cfg(feature = "research")]
    fn bounded_proxy_power(k: usize, d_samples: f64) -> (f64, f32) {
        let duration = BOUNDED_HOLD_SEC + BOUNDED_ADSR.release_sec;
        let delay = (k as f64 + 0.5) * d_samples / 16.0;
        let age = (delay / f64::from(BOUNDED_FS)) as f32;
        let attack = BOUNDED_ADSR
            .attack_sec
            .max(1.0 / BOUNDED_FS as f32)
            .min(BOUNDED_HOLD_SEC);
        let before_release = if age < attack {
            age / attack
        } else {
            BOUNDED_ADSR.sustain_level
                + (1.0 - BOUNDED_ADSR.sustain_level)
                    * (-6.908 * (age - attack) / BOUNDED_ADSR.decay_sec).exp()
        };
        let gain = before_release
            * if age < BOUNDED_HOLD_SEC {
                1.0
            } else {
                ((duration - age) / BOUNDED_ADSR.release_sec.max(1e-12)).clamp(0.0, 1.0)
            };
        (delay, gain * gain)
    }

    /// The fallback span of §4.3 when no body record lends its own.
    #[cfg(feature = "research")]
    fn bounded_proxy_span() -> f64 {
        f64::from((BOUNDED_HOLD_SEC + BOUNDED_ADSR.release_sec).min(4.0)) * f64::from(BOUNDED_FS)
    }

    #[cfg(feature = "research")]
    fn bounded_recipe(freq_hz: f32) -> footprint::Recipe {
        footprint::Recipe {
            renderer_phase3: false,
            body: crate::life::sound::BodySnapshot {
                kind: crate::life::sound::BodyKind::Sine,
                attack_noise: 0.,
                amp_scale: 1.0,
                brightness: 0.6,
                inharmonic: 0.0,
                spread: 0.0,
                unison: 1,
                motion: 0.0,
                ratios: None,
            },
            freq_hz,
            hold: (BOUNDED_HOLD_SEC * BOUNDED_FS as f32) as u64,
            adsr: Some(BOUNDED_ADSR),
            modulator: crate::life::sound::RenderModulatorSpec::Unmodulated,
            smoothing_tau_sec: 0.02,
            fs: BOUNDED_FS as f32,
        }
    }

    #[cfg(feature = "research")]
    fn bounded_record(
        identity: footprint::Identity,
        state: footprint::State,
        power: [f64; 16],
        d_samples: u64,
    ) -> footprint::Record {
        footprint::Record {
            identity,
            requested_at: 40,
            computed_at: 60,
            received_at: Some(80),
            d_samples,
            truncated: false,
            state,
            energies: [0.0; 16],
            power,
            representative: footprint::Representative {
                amp: 1.0,
                kick_strength: 1.0,
                seed: 0,
                hold_samples: d_samples,
                rhythms_default: true,
            },
        }
    }

    /// Independent restatement of the §4.4 overlap cost over sixteen bins.
    #[cfg(feature = "research")]
    fn bounded_expected_cost(
        at: f64,
        due: f64,
        period: f64,
        bins: [(f64, f32); 16],
        forecast: &TemporalForecast,
    ) -> f32 {
        let (mut mass, mut overlap) = (0.0f32, 0.0f32);
        for (delay, power) in bins {
            mass += power;
            if let Some(energy) = forecast.sustained_energy_at(at + delay) {
                for (own, other) in BOUNDED_OWN.into_iter().zip(energy) {
                    let own = own * power;
                    overlap += own * other / (own + other + 1e-12);
                }
            }
        }
        let displacement = (at - due) / period;
        let own_total: f32 = BOUNDED_OWN.iter().sum();
        (displacement * displacement) as f32 + 6.0 * 0.8 * overlap / (own_total * mass).max(1e-12)
    }

    #[cfg(feature = "research")]
    fn bounded_body_config() -> crate::config::TemporalOnsetComparisonConfig {
        crate::config::TemporalOnsetComparisonConfig {
            footprint: crate::config::FootprintSource::Body,
            ..Default::default()
        }
    }

    /// One decision from the state the tracker holds: `(at, due, period, context)`.
    #[cfg(feature = "research")]
    fn bounded_decision(
        tracker: &FootprintTracker,
        forecast: &TemporalForecast,
    ) -> (f64, f64, f64, ParticipationContextPrediction) {
        let mut policy = bounded_policy(Some(bounded_body_config()));
        policy.set_body_footprint(tracker.selected());
        // Later than every record timestamp below, as §5.3 requires of any decision.
        policy
            .candidate(100, 1300, true, Some(forecast), None)
            .unwrap();
        let (at, context) = policy.planned.unwrap();
        (at, policy.due_frame, policy.period_frames, context.unwrap())
    }

    #[test]
    fn frozen_opportunity_preserves_due_plan_and_renewal_state() {
        use crate::life::action_candidates::OpportunityBasis;
        let mut policy = TemporalParticipation::new(1000, 2.0, 0.0, 0, 59, 16);
        let mut control = TemporalParticipation::new(1000, 2.0, 0.0, 0, 59, 16);
        policy.set_flow_depth(0.8);
        control.set_flow_depth(0.8);
        for _ in 0..20 {
            let issue = policy.last_onset.map_or(0, |last| last + 1);
            let due = policy.opportunity(issue).unwrap();
            assert_eq!(policy.intrinsic_due_for_selected(due.at), None);
            assert_eq!(due.basis, OpportunityBasis::ParticipationDue);
            assert_eq!(policy.opportunity(issue), Some(due));
            let end = due.at + 1000;
            let actual = policy.candidate(issue, end, true, None, None).unwrap();
            let expected = control.candidate(issue, end, true, None, None).unwrap();
            assert_eq!(actual, expected);
            assert_eq!(actual, due.at);
            let planned = policy.opportunity(issue).unwrap();
            assert_eq!(planned.at, actual);
            assert_eq!(planned.basis, OpportunityBasis::ParticipationPlanned);
            assert_eq!(policy.intrinsic_due_for_selected(actual), Some(due.at));
            assert_eq!(policy.intrinsic_due_for_selected(actual + 1), None);
            assert!(policy.opportunity(actual + 1).is_none());
            policy.resolve(actual, true);
            assert_eq!(policy.intrinsic_due_for_selected(actual), None);
            control.resolve(expected, true);
        }
    }

    #[test]
    fn learned_acoustic_continuations_change_participation_after_equal_silence() {
        let fs = 24_000;
        let window = 240;
        let mut choices = Vec::new();
        let mut uncoupled = Vec::new();
        let mut recurrence_choices = Vec::new();
        let mut predictions = Vec::new();
        for final_order in [false, true] {
            let mut observer = AcousticTemporalExpectation::new(fs).unwrap();
            let mut own = OwnSoundHistory::new(&observer, 0);
            let mut rng = SmallRng::seed_from_u64(7301);
            for episode in 0..49 {
                let order = if episode == 48 {
                    final_order
                } else {
                    rng.random::<bool>()
                };
                let windows = if episode == 48 { 80 } else { 150 };
                for index in 0..windows {
                    let start = (episode * 150 + index) * window;
                    let audio: [f32; 240] = std::array::from_fn(|i| {
                        let t = (index * window + i) as f64 / fs as f64;
                        let mut signal = 0.0;
                        for (at, duration, high) in
                            [(0.05, 0.2, order), (0.25, 0.2, !order), (1.0, 0.15, order)]
                        {
                            let age = t - at;
                            if age >= 0.0 && age < duration {
                                let gain = (age / 0.005).min((duration - age) / 0.005).min(1.0);
                                let hz = if high { 1800.0 } else { 180.0 };
                                signal += 0.3 * gain * (std::f64::consts::TAU * hz * age).sin();
                            }
                        }
                        signal as f32
                    });
                    own.process(start as u64, &[0.0; 240], &[0.0; 240], &audio, |_, _, _| {});
                    observer.process(start as u64, &audio, |_| {});
                    if (index + 1) % 10 == 0 {
                        let mut forecast = observer.forecast().unwrap();
                        observer.use_external_energy(&mut forecast, &mut own.external);
                    }
                }
            }
            let now = ((48 * 150 + 80) * window) as u64;
            assert_eq!(
                own.observed_external_energy(now - window as u64, now),
                Some([0.0; 3])
            );
            let mut forecast = observer.forecast().unwrap();
            let recurrence = forecast;
            observer.use_external_energy(&mut forecast, &mut own.external);
            predictions.push(forecast.energy_window_after(now + fs as u64 / 5).unwrap().2);
            let mut selected = Vec::new();
            let mut intrinsic = Vec::new();
            let mut baseline = Vec::new();
            // Cross body pace, duration, band and readiness rather than force every body to react.
            for rate in [0.8, 1.5, 3.0] {
                for hold in [0.04, 0.16, 0.4] {
                    for band in 0..3 {
                        for ready in [0.04, 0.16, 0.3] {
                            for (target, coupling, input) in [
                                (&mut intrinsic, 0.0, &forecast),
                                (&mut baseline, 1.0, &recurrence),
                                (&mut selected, 1.0, &forecast),
                            ] {
                                let mut voice = TemporalParticipation::new(
                                    fs,
                                    rate,
                                    coupling,
                                    now,
                                    21,
                                    window as u64,
                                );
                                voice.due_frame = now as f64 + ready * fs as f64;
                                voice.set_sound_duration(hold, None);
                                let mut energy = [0.0; 3];
                                energy[band] = 0.03;
                                voice.set_overlap(1.0, energy);
                                target.push(voice.candidate(
                                    now,
                                    now + 2 * fs as u64,
                                    true,
                                    Some(input),
                                    None,
                                ));
                            }
                        }
                    }
                }
            }
            choices.push(selected);
            uncoupled.push(intrinsic);
            recurrence_choices.push(baseline);
        }
        assert_eq!(uncoupled[0], uncoupled[1]);
        assert_ne!(predictions[0], predictions[1]);
        let differing = choices[0]
            .iter()
            .zip(&choices[1])
            .filter(|(a, b)| a != b)
            .count();
        let newly_differing = (0..choices[0].len())
            .filter(|&i| {
                choices[0][i] != choices[1][i]
                    && recurrence_choices[0][i] == recurrence_choices[1][i]
            })
            .count();
        println!(
            "paired bodies={} different={differing} new relative to recurrence={newly_differing}",
            choices[0].len()
        );
        assert!(newly_differing > 0, "predictions={predictions:?}");
    }

    #[test]
    fn shared_acoustic_cadence_preserves_distinct_action_positions() {
        let fs = 48_000;
        let mut observer = AcousticTemporalExpectation::new(fs).unwrap();
        let mut voices =
            [1, 21, 42].map(|seed| TemporalParticipation::new(fs, 2.0, 0.8, 0, seed, fs as u64));
        // Controlled starting positions test collapse; production assigns no seats.
        for (voice, fraction) in voices.iter_mut().zip([0.1, 0.35, 0.8]) {
            voice.due_frame = fraction * voice.period_frames;
        }
        let mut control = TemporalParticipation::new(fs, 2.0, 0.0, 0, 21, fs as u64);
        let mut onsets: [Vec<u64>; 3] = std::array::from_fn(|_| Vec::new());
        let initial_separation = (voices[0].due_frame - voices[1].due_frame).abs();
        for hop in 0..4000 {
            let now = hop * 480;
            let forecast = observer.forecast();
            for (voice, track) in voices.iter_mut().zip(&mut onsets) {
                if voice.needs_forecast(now, now + 480) {
                    voice.update_reference(now, forecast.as_ref());
                }
                // Isolate cadence from placement scoring against the same sound.
                if let Some(tick) = voice.candidate(now, now + 480, true, None, None) {
                    voice.resolve(tick, true);
                    track.push(tick);
                }
            }
            control.update_reference(now, forecast.as_ref());
            let audio: [f32; 480] = std::array::from_fn(|i| {
                let age = ((now + i as u64) % 28_800) as f32 / fs as f32;
                0.5 * (std::f32::consts::TAU * 180.0 * age).sin() * (-age / 0.012).exp()
            });
            observer.process(now, &audio, |_| {});
        }
        assert_eq!(control.period_frames(), 24_000.0);
        for voice in &voices {
            assert!((voice.period_frames() - 28_800.0).abs() < 96.0);
        }
        assert!(initial_separation > 480.0);
        for i in 0..3 {
            let late: Vec<_> = onsets[i]
                .iter()
                .copied()
                .filter(|t| *t >= 30 * fs as u64)
                .collect();
            assert!(late.len() >= 15);
            assert!(late.windows(2).all(|w| w[1].abs_diff(w[0] + 28_800) < 96));
            for other in onsets.iter().skip(i + 1) {
                let separation = late
                    .iter()
                    .map(|t| other.iter().map(|o| o.abs_diff(*t)).min().unwrap())
                    .min()
                    .unwrap();
                assert!(separation > 480, "positions collapsed: {separation}");
            }
        }
    }

    #[test]
    fn reference_updates_preserve_cycle_fraction_and_committed_actions() {
        let fs = 48_000;
        let mut observer = AcousticTemporalExpectation::new(fs).unwrap();
        for hop in 0..2000 {
            let now = hop * 480;
            let audio: [f32; 480] = std::array::from_fn(|i| {
                let age = ((now + i) % 28_800) as f32 / fs as f32;
                0.5 * (std::f32::consts::TAU * 180.0 * age).sin() * (-age / 0.012).exp()
            });
            observer.process(now as u64, &audio, |_| {});
        }
        let now = 20 * fs as u64;
        let forecast = observer.forecast().unwrap();
        let mut voice = TemporalParticipation::new(fs, 2.0, 0.8, now, 21, fs as u64);
        let before = (voice.due_frame - now as f64) / voice.period_frames;
        voice.update_reference(now - 1, Some(&forecast));
        assert_eq!(
            voice.period_frames, 24_000.0,
            "future input must not be used"
        );
        voice.update_reference(now, Some(&forecast));
        assert!(voice.period_frames > 24_000.0);
        let after = (voice.due_frame - now as f64) / voice.period_frames;
        assert!((after - before).abs() < 1e-12);
        let period = voice.period_frames;
        let due = voice.due_frame;
        voice.update_reference(now + 480, Some(&forecast));
        assert_eq!(
            voice.period_frames, period,
            "cached evidence must be applied once"
        );
        assert_eq!(voice.due_frame, due);
        voice
            .candidate(now, now + fs as u64, true, None, None)
            .unwrap();
        let planned = voice.planned;
        voice.update_reference(now + 960, None);
        assert_eq!(voice.planned, planned);
        assert_eq!(voice.period_frames, period);
        voice.resolve(planned.unwrap().0.round() as u64, true);
        voice.update_reference(now + 2 * fs as u64, None);
        assert!(
            voice.period_frames < period,
            "missing reference relaxes toward the bodily prior"
        );
    }

    #[test]
    fn waiting_for_sound_to_clear_does_not_retrain_the_bodily_tempo() {
        let mut voice = TemporalParticipation::new(1000, 2.0, 0.8, 10_000, 21, 1000_u64);
        voice.due_frame = 10_000.0;
        assert_eq!(voice.advance(10_000, 10_001, true, None), Some(10_000));
        voice.set_overlap(0.8, [1.0, 0.0, 0.0]);
        let occupied = TemporalForecast::energy_fixture(1000, 10_480, |sec| {
            if sec < 0.13 {
                [10.0, 0.0, 0.0]
            } else {
                [0.0; 3]
            }
        });
        let onset = voice
            .candidate(10_480, 11_000, true, Some(&occupied), None)
            .unwrap();
        assert!(onset > 10_500 && onset < 10_750, "{onset}");
        assert_eq!(voice.intrinsic_due_for_selected(onset), Some(10_500));
        assert_ne!(voice.intrinsic_due_for_selected(onset), Some(onset));
        voice.resolve(onset, true);
        assert_eq!(voice.intrinsic_due_for_selected(onset), None);
        assert_eq!(voice.period_frames(), 500.0);
    }

    #[test]
    fn flow_keeps_committed_actions_and_still_responds_to_acoustic_overlap() {
        let mut voice = TemporalParticipation::new(1000, 2.0, 0.8, 10_000, 21, 1000_u64);
        voice.period_frames = 600.0;
        voice.last_reference_frame = Some(9000);
        voice.due_frame = 10_000.0;
        let onset = voice.candidate(10_000, 10_001, true, None, None).unwrap();
        let planned = voice.planned;
        voice.set_flow_depth(0.65);
        assert_eq!(voice.planned, planned);
        assert_eq!(voice.period_frames(), 500.0);
        assert!(voice.last_reference_frame.is_none());
        voice.resolve(onset, true);

        voice.due_frame = 11_000.0;
        voice.set_overlap(0.8, [1.0, 0.0, 0.0]);
        let occupied = TemporalForecast::energy_fixture(1000, 11_000, |_| [10.0, 0.0, 0.0]);
        assert_eq!(voice.advance(11_000, 11_001, true, Some(&occupied)), None);
        assert!(voice.skipped_cycles > 0);
        assert_eq!(voice.period_frames(), 500.0);
        let next = voice.advance(11_001, 15_001, true, Some(&occupied));
        assert!(next.is_some_and(|tick| tick > 11_000));
        assert_eq!(voice.skipped_cycles, 0);
    }

    #[test]
    fn acoustic_advance_cannot_exceed_the_maximum_onset_rate() {
        for fs in [48_000, 48_001] {
            let now = 10 * fs as u64;
            let mut voice = TemporalParticipation::new(fs, 200.0, 0.3, now, 21, fs as u64);
            voice.due_frame = now as f64;
            let min_gap = (fs as f64 / 200.0).ceil() as u64;
            voice.last_onset = Some(now - min_gap);
            voice.set_sound_duration(0.001, None);
            voice.set_overlap(0.8, [1.0, 0.0, 0.0]);
            let forecast = TemporalForecast::energy_fixture(fs, now - fs as u64 / 100, |sec| {
                [sec as f32 * 100.0, 0.0, 0.0]
            });
            let mut unconstrained = TemporalParticipation::new(fs, 200.0, 0.3, now, 21, fs as u64);
            unconstrained.due_frame = now as f64;
            unconstrained.set_sound_duration(0.001, None);
            unconstrained.set_overlap(0.8, [1.0, 0.0, 0.0]);
            assert!(
                unconstrained
                    .candidate(now - 48, now + 480, true, Some(&forecast), None)
                    .unwrap()
                    < now,
                "the fixture must favor an early onset"
            );
            let onset = voice
                .candidate(now - 48, now + 480, true, Some(&forecast), None)
                .unwrap();
            assert!(onset - voice.last_onset.unwrap() >= min_gap);
        }
    }

    #[test]
    fn overlap_can_skip_a_cycle_but_cannot_prescribe_permanent_silence() {
        let mut voice = TemporalParticipation::new(1000, 2.0, 0.8, 10_000, 21, 1000_u64);
        voice.set_overlap(0.8, [1.0, 0.0, 0.0]);
        voice.due_frame = 10_000.0;
        let occupied = TemporalForecast::energy_fixture(1000, 10_000, |_| [10.0, 0.0, 0.0]);
        assert_eq!(
            voice.candidate(10_000, 10_001, true, Some(&occupied), None),
            None
        );
        assert_eq!(voice.skipped_cycles, 1);
        assert!(voice.memory.is_none() && voice.last_onset.is_none());
        let tick = voice
            .candidate(10_001, 12_001, true, Some(&occupied), None)
            .unwrap();
        assert!((11_000..=12_000).contains(&tick), "{tick}");
        voice.resolve(tick, true);
        assert_eq!(voice.skipped_cycles, 0);

        for (coupling, profile) in [(0.0, [1.0, 0.0, 0.0]), (0.8, [0.0, 1.0, 0.0])] {
            let mut control = TemporalParticipation::new(1000, 2.0, coupling, 10_000, 21, 1000_u64);
            control.due_frame = 10_000.0;
            control.set_overlap(0.8, profile);
            assert_eq!(
                control.candidate(10_000, 10_001, true, Some(&occupied), None),
                Some(10_000)
            );
        }
    }

    #[test]
    fn duration_changes_the_action_and_withdrawal_releases_waiting() {
        let occupied = TemporalForecast::energy_fixture(1000, 10_000, |sec| {
            if (0.2..0.7).contains(&sec) {
                [10.0, 0.0, 0.0]
            } else {
                [0.0; 3]
            }
        });
        let mut short = TemporalParticipation::new(1000, 2.0, 0.8, 10_000, 21, 1000_u64);
        let mut long = TemporalParticipation::new(1000, 2.0, 0.8, 10_000, 21, 1000_u64);
        for voice in [&mut short, &mut long] {
            voice.due_frame = 10_000.0;
            voice.set_overlap(0.8, [1.0, 0.0, 0.0]);
        }
        short.set_sound_duration(0.08, None);
        long.set_sound_duration(1.5, None);
        assert_eq!(
            short.candidate(10_000, 10_001, true, Some(&occupied), None),
            Some(10_000)
        );
        assert_eq!(
            long.candidate(10_000, 10_001, true, Some(&occupied), None),
            None
        );
        assert!(long.skipped_cycles > 0 || long.planned.unwrap().0 > 10_000.0);
        // New evidence affects the next uncommitted decision; no retrospective replay.
        long.planned = None;
        long.due_frame = 11_000.0;
        let silent = TemporalForecast::energy_fixture(1000, 11_000, |_| [0.0; 3]);
        assert_eq!(
            long.candidate(11_000, 11_001, true, Some(&silent), None),
            Some(11_000)
        );
    }

    #[test]
    fn no_evidence_preserves_bodily_pace_without_a_shared_phase() {
        let mut voices = [1, 21, 42]
            .map(|seed| TemporalParticipation::new(48_000, 2.0, 0.7, 0, seed, 48_000_u64));
        let mut onsets: [Vec<u64>; 3] = std::array::from_fn(|_| Vec::new());
        for now in (0..48_000 * 15).step_by(480) {
            for (voice, track) in voices.iter_mut().zip(&mut onsets) {
                if let Some(onset) = voice.advance(now, now + 480, true, None) {
                    track.push(onset);
                }
            }
        }
        for track in &onsets {
            assert!(track.len() >= 29);
            assert!(track.windows(2).all(|w| w[1] - w[0] == 24_000));
        }
        assert!(onsets[0][0].abs_diff(onsets[1][0]) > 480);
        assert!(onsets[1][0].abs_diff(onsets[2][0]) > 480);
    }

    #[test]
    fn shifting_the_audio_clock_origin_does_not_change_bodily_actions() {
        let shift = 12_345;
        let mut original = TemporalParticipation::new(48_000, 2.0, 0.7, 0, 21, 48_000_u64);
        let mut shifted = TemporalParticipation::new(48_000, 2.0, 0.7, shift, 21, 48_000_u64);
        for now in (0..48_000 * 15).step_by(480) {
            let a = original.advance(now, now + 480, true, None);
            let b = shifted.advance(now + shift, now + shift + 480, true, None);
            assert_eq!(a.map(|tick| tick + shift), b);
        }
    }

    #[test]
    fn inaudible_actions_do_not_learn_a_relation_or_reset_every_body() {
        let mut voice = TemporalParticipation::new(48_000, 2.0, 0.7, 0, 21, 48_000_u64);
        for now in (0..48_000 * 12).step_by(480) {
            assert!(voice.advance(now, now + 480, false, None).is_none());
        }
        assert!(voice.memory.is_none());
        assert!(voice.last_onset.is_none());
        let due = voice.due_frame.round() as u64;
        let mut resumed = Vec::new();
        for now in (48_000 * 12..48_000 * 14).step_by(480) {
            if let Some(onset) = voice.advance(now, now + 480, true, None) {
                resumed.push(onset);
            }
        }
        assert_eq!(resumed[0], due);
    }

    #[test]
    fn selection_and_rejected_execution_do_not_update_action_memory() {
        let mut observer = AcousticTemporalExpectation::new(48_000).unwrap();
        for now in (0..480_000).step_by(480) {
            let audio: [f32; 480] = std::array::from_fn(|i| {
                let age = ((now + i) % 24_000) as f32 / 48_000.0;
                (std::f32::consts::TAU * 180.0 * age).sin() * (-age / 0.012).exp()
            });
            observer.process(now as u64, &audio, |_| {});
        }
        let forecast = observer.forecast().unwrap();
        for steady in [false, true] {
            let mut voice = TemporalParticipation::new(48_000, 10.0, 0.7, 480_000, 21, 48_000_u64);
            voice.set_steady(steady);
            let tick = voice
                .candidate(480_000, 486_000, true, Some(&forecast), None)
                .unwrap();
            assert!(
                voice
                    .planned
                    .unwrap()
                    .1
                    .unwrap()
                    .pred_external_band_energy
                    .iter()
                    .flatten()
                    .map(|v| v * v)
                    .sum::<f32>()
                    > 0.0
            );
            assert!(voice.memory.is_none());
            assert!(voice.last_onset.is_none());
            voice.resolve(tick, false);
            assert!(voice.memory.is_none());
            assert!(voice.last_onset.is_none());
            let rejected_tick = tick;
            let mut voice = TemporalParticipation::new(48_000, 10.0, 0.7, 480_000, 21, 48_000_u64);
            voice.set_steady(steady);
            let tick = voice
                .candidate(480_000, 486_000, true, Some(&forecast), None)
                .unwrap();
            assert_eq!(tick, rejected_tick);
            voice.resolve(tick, true);
            assert!(
                voice.memory.is_none(),
                "execution has not supplied acoustic results yet"
            );
            assert_eq!(voice.pending_contexts.len(), 1);
            let pending = voice.pending_contexts.clone();
            assert_eq!(voice.last_onset, Some(tick));
            let due = voice.due_frame;
            voice.set_flow_depth(0.8);
            assert!(voice.memory.is_none());
            assert_eq!(voice.pending_contexts, pending);
            assert_eq!(voice.last_onset, Some(tick));
            assert_eq!(voice.due_frame, due);
        }
    }

    #[test]
    fn actual_context_waits_for_complete_windows_and_changes_the_next_choice() {
        let fs = 48_000;
        let mut choices = Vec::new();
        for frequency in [40.0, 14_000.0] {
            let observer = AcousticTemporalExpectation::new(fs).unwrap();
            let mut own = OwnSoundHistory::new(&observer, 0);
            let forecast = TemporalForecast::energy_fixture(fs, 0, |_| [0.0, 1.0, 0.0]);
            let mut voice = TemporalParticipation::new(fs, 2.0, 0.7, 0, 21, 512);
            voice.due_frame = 0.0;
            let onset = voice
                .candidate(0, 512, true, Some(&forecast), None)
                .unwrap();
            voice.resolve(onset, true);
            assert!(voice.memory.is_none());
            let issued = *voice.pending_contexts.front().unwrap();
            let footprint = issued.external_energy_footprint.unwrap();
            assert_eq!(footprint.requested[0], onset);
            assert!(
                footprint
                    .points
                    .iter()
                    .flatten()
                    .all(|point| point.band_energy_sum == Some(1.))
            );
            let end = issued.target_end_frames[1] as usize;
            let audio: Vec<f32> = (0..end)
                .map(|i| 0.2 * (std::f32::consts::TAU * frequency * i as f32 / fs as f32).sin())
                .collect();
            let silent = vec![0.0; end];
            let mut updates = Vec::new();
            own.process(
                0,
                &silent[..end - 1],
                &silent[..end - 1],
                &audio[..end - 1],
                |_, _, _| {},
            );
            voice.observe_context(&own, |u| updates.push(u));
            assert!(voice.memory.is_none() && updates.is_empty());
            own.process(
                (end - 1) as u64,
                &silent[end - 1..],
                &silent[end - 1..],
                &audio[end - 1..],
                |_, _, _| {},
            );
            voice.observe_context(&own, |u| updates.push(u));
            assert_eq!(updates.len(), 1);
            assert_eq!(updates[0].prediction, issued);
            assert_eq!(updates[0].status, "observed");
            let expected = std::array::from_fn(|i| {
                own.observed_external_energy(
                    issued.target_start_frames[i],
                    issued.target_end_frames[i],
                )
                .unwrap()
            });
            assert_eq!(voice.memory, Some(expected));
            assert_ne!(voice.memory, Some(issued.pred_external_band_energy));
            voice.observe_context(&own, |u| updates.push(u));
            assert_eq!(updates.len(), 1, "results must not train twice");
            let next = TemporalForecast::energy_fixture(fs, end as u64, |sec| {
                if sec < 0.55 {
                    [1.0, 0.0, 0.0]
                } else {
                    [0.0, 0.0, 1.0]
                }
            });
            choices.push(
                voice
                    .candidate(end as u64, fs as u64, true, Some(&next), None)
                    .unwrap(),
            );
        }
        assert!(
            choices[1] > choices[0],
            "observed contexts should choose different positions: {choices:?}"
        );
    }

    #[test]
    fn unavailable_context_is_discarded_without_learning_silence() {
        let fs = 1000;
        let mut voice = TemporalParticipation::new(fs, 2.0, 0.7, 0, 21, 512);
        voice.due_frame = 0.0;
        let forecast = TemporalForecast::energy_fixture(fs, 0, |_| [1.0; 3]);
        let onset = voice.candidate(0, 1, true, Some(&forecast), None).unwrap();
        voice.resolve(onset, true);
        let mut observer = AcousticTemporalExpectation::new(fs).unwrap();
        observer.process(1000, &[0.0; 10], |_| {});
        let own = OwnSoundHistory::new(&observer, 1010);
        let mut updates = Vec::new();
        voice.observe_context(&own, |u| updates.push(u));
        assert_eq!(updates.len(), 1);
        assert_eq!(updates[0].status, "outside_observed_history");
        assert!(updates[0].perc_external_band_energy.is_none());
        assert!(voice.memory.is_none() && voice.pending_contexts.is_empty());
    }

    #[cfg(feature = "profile-alloc")]
    #[test]
    fn maximum_rate_context_backlog_updates_without_steady_state_allocations() {
        let fs = 48_001;
        let hop = 16_384;
        let observer = AcousticTemporalExpectation::new(fs).unwrap();
        let mut own = OwnSoundHistory::new(&observer, 0);
        let mut voice = TemporalParticipation::new(fs, 200.0, 0.7, 0, 21, hop);
        let capacity = voice.pending_contexts.capacity();
        let silent = vec![0.0; hop as usize];
        let external = vec![0.125; hop as usize];
        let mut updates = 0;
        let mut peak_pending = 0;
        crate::runtime_profile::begin_allocations();
        for i in 0..40 {
            let now = i * hop;
            let forecast =
                TemporalForecast::energy_fixture(fs, own.observed_through_frame(), |_| [0.1; 3]);
            let mut cursor = now;
            while let Some(onset) = voice.candidate(cursor, now + hop, true, Some(&forecast), None)
            {
                voice.resolve(onset, true);
                cursor = onset + 1;
            }
            peak_pending = peak_pending.max(voice.pending_contexts.len());
            own.process(now, &silent, &silent, &external, |_, _, _| {});
            voice.observe_context(&own, |_| updates += 1);
        }
        let allocations = crate::runtime_profile::finish_allocations().unwrap();
        assert_eq!(allocations.count, 0);
        assert_eq!(allocations.bytes, 0);
        assert_eq!(voice.pending_contexts.capacity(), capacity);
        assert!(peak_pending > 60 && peak_pending <= capacity);
        assert!(updates > 2000);
    }

    #[test]
    fn observed_context_changes_action_while_zero_coupling_remains_intrinsic() {
        let fs = 48_000;
        let mut observer = AcousticTemporalExpectation::new(fs).unwrap();
        let mut own = OwnSoundHistory::new(&observer, 0);
        let mut voice = TemporalParticipation::new(fs, 2.0, 0.7, 0, 21, fs as u64);
        let mut control = TemporalParticipation::new(fs, 2.0, 0.0, 0, 21, fs as u64);
        let mut actions = Vec::new();
        let mut controls = Vec::new();
        let mut forecast = None;
        for hop in 0..4000 {
            let now = hop * 480;
            if let Some(onset) = voice.advance(now, now + 480, true, forecast.as_ref()) {
                actions.push(onset);
            }
            if let Some(onset) = control.advance(now, now + 480, true, forecast.as_ref()) {
                controls.push(onset);
            }
            let audio: [f32; 480] = std::array::from_fn(|i| {
                let t = (now + i as u64) as f32 / fs as f32;
                let phase = if t < 20.0 { t % 0.5 } else { (t - 20.0) % 0.54 };
                let a = (std::f32::consts::TAU * 180.0 * phase).sin() * (-phase / 0.012).exp();
                let age = (phase - 0.31).rem_euclid(if t < 20.0 { 0.5 } else { 0.54 });
                a * 0.6 + (std::f32::consts::TAU * 1800.0 * age).sin() * (-age / 0.012).exp() * 0.5
            });
            own.process(now, &[0.0; 480], &[0.0; 480], &audio, |_, _, _| {});
            voice.observe_context(&own, |_| {});
            observer.process(now, &audio, |_| {});
            forecast = observer.forecast();
        }
        assert!(voice.memory.is_some());
        assert_ne!(actions, controls);
        assert!(controls.windows(2).all(|w| w[1] - w[0] == 24_000));
        assert!(actions.windows(2).all(|w| w[1] - w[0] > 12_000));
        let differing = actions
            .iter()
            .zip(&controls)
            .filter(|(a, b)| a.abs_diff(**b) > 480)
            .count();
        assert!(
            differing > 10,
            "only {differing} actions responded to observed context"
        );
    }
}

#[cfg(test)]
#[path = "sustained_participation_policy_tests.rs"]
#[cfg(feature = "research")]
mod sustained_participation_policy_tests;

#[cfg(test)]
#[path = "shape_policy_clock_tests.rs"]
mod articulation_persistence_clock_tests;
