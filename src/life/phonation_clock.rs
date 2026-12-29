use super::*;

pub(crate) use crate::life::time::beat_clock::{BeatClock, COUPLING_PULL_K, MAX_ONSET_RATE_HZ};

#[derive(Clone, Debug)]
#[cfg(feature = "research")]
struct ExpressionClock {
    rate: f64,
    score: f64,
    phase: f64,
    first_gate: u64,
    first_phase: f64,
}

#[derive(Clone, Debug)]
pub struct CouplingClock {
    pub(crate) beat: BeatClock,
    motion: Option<BeatMotion>,
    #[cfg(feature = "research")]
    pub(crate) research: ResearchCouplingClock,
}

#[cfg(feature = "research")]
#[derive(Clone, Debug, Default)]
pub(crate) struct ResearchCouplingClock {
    pub(crate) expression: Option<crate::scenario::expression::Expression>,
    expression_clock: Option<ExpressionClock>,
}

#[derive(Clone, Debug)]
struct BeatMotion {
    own: f64,
    motion: f64,
    carry: f64,
}

impl CouplingClock {
    pub(super) fn listen_first(&mut self, weight: f32) {
        let own = 1.0 - f64::from(weight);
        self.motion = (weight > 0.0).then_some(BeatMotion {
            own,
            motion: own,
            carry: 0.0,
        });
    }

    /// Both phases refer to the end of the observed hop, including the lead for action.
    pub(crate) fn hear_attack(&mut self, age_sec: f64, beat: crate::core::meter::MeterBand) {
        use crate::core::body_meter::{PUSH, STILL, wrap_half};
        let Some(movement) = &mut self.motion else {
            return;
        };
        let attack = age_sec * f64::from(self.beat.intrinsic_rate_hz);
        let heard = f64::from(beat.phase) / std::f64::consts::TAU;
        let target = attack
            + f64::from(beat.confidence) * wrap_half(heard - attack)
            + f64::from(self.beat.microtiming);
        let error = wrap_half(target - self.beat.phase);
        let agreement = if movement.motion < STILL {
            1.0
        } else {
            (std::f64::consts::TAU * error).cos().max(0.0)
        };
        let free = 1.0 - movement.motion;
        let placed = self.beat.phase + free * error;
        // A phase correction cannot consume or replay a moving clock's next gate.
        let cycle = self.beat.phase.floor();
        self.beat.phase = if movement.motion < STILL {
            placed.rem_euclid(1.0)
        } else {
            placed.clamp(cycle, (cycle + 1.0).next_down())
        };
        movement.motion += PUSH * free * agreement;
        // Allow the listener's onset window around the next expected attack.
        movement.carry =
            1.0 + f64::from(crate::core::onset::REFRACTORY_SEC * self.beat.intrinsic_rate_hz);
    }

    pub(crate) fn new(
        coupling: f32,
        base_rate_hz: f32,
        flow_depth: f32,
        microtiming: f32,
        seed: u64,
    ) -> Self {
        Self {
            motion: None,
            beat: BeatClock::new(coupling, base_rate_hz, flow_depth, microtiming, seed),
            #[cfg(feature = "research")]
            research: Default::default(),
        }
    }

    pub(crate) fn nominal_period_ticks(&self, fs: f32) -> Option<f64> {
        self.beat.nominal_period_ticks(fs)
    }

    #[cfg(test)]
    fn velocity_from_rhythms(&self, rhythms: &MeterState) -> (f32, f32, f32) {
        self.beat.velocity(rhythms.beat)
    }

    pub(super) fn gather_candidates_impl(
        &mut self,
        ctx: &CoreTickCtx,
        out: &mut Vec<CandidatePoint>,
    ) {
        self.gather_rhythm(ctx.fs, ctx.now_tick, ctx.frame_end, &ctx.rhythms, out);
    }

    pub(crate) fn gather_rhythm(
        &mut self,
        fs: f32,
        now_tick: Tick,
        frame_end: Tick,
        rhythms: &MeterState,
        out: &mut Vec<CandidatePoint>,
    ) {
        self.gather_rhythm_subdivided(fs, now_tick..frame_end, rhythms, out, None);
    }

    #[cfg(feature = "research")]
    pub(crate) fn expression_gate_tick(&self, gate: f64, fs: f32) -> Option<Tick> {
        let expression = self.research.expression?;
        let clock = self.research.expression_clock.as_ref()?;
        let cycles = clock.first_phase + gate - clock.first_gate as f64 - clock.phase;
        Some(
            (expression.performance(clock.score + cycles / clock.rate) * f64::from(fs)).round()
                as Tick,
        )
    }

    pub(crate) fn gather_rhythm_subdivided(
        &mut self,
        fs: f32,
        interval: std::ops::Range<Tick>,
        rhythms: &MeterState,
        out: &mut Vec<CandidatePoint>,
        subdivisions: Option<(u8, &mut Vec<CandidatePoint>)>,
    ) {
        let beat = rhythms.beat;
        if let Some(movement) = &mut self.motion {
            use crate::core::body_meter::{KEEP_CYCLES, STILL};
            let cycles = interval.end.saturating_sub(interval.start) as f64
                * f64::from(self.beat.intrinsic_rate_hz)
                / f64::from(fs);
            let quiet = cycles - movement.carry;
            movement.carry = (-quiet).max(0.0);
            if quiet > 0.0 {
                movement.motion =
                    movement.own + (movement.motion - movement.own) * (-quiet / KEEP_CYCLES).exp();
            }
            if movement.motion < STILL {
                return;
            }
        }
        #[cfg(feature = "research")]
        if let Some((expression, entry)) = self
            .research
            .expression
            .map(|e| {
                let entry = (e.start * f64::from(fs)).round() as Tick;
                (e, entry)
            })
            .filter(|(_, entry)| interval.end > *entry)
        {
            let mut subdivisions = subdivisions;
            if interval.start < entry {
                self.beat.gather_subdivided(
                    fs,
                    interval.start..entry,
                    beat,
                    out,
                    subdivisions.as_mut().map(|(n, p)| (*n, &mut **p)),
                );
            }
            let start = interval.start.max(entry);
            let end = interval
                .end
                .min((expression.performance(expression.end) * f64::from(fs)).round() as Tick);
            if end <= start {
                return;
            }
            if self.research.expression_clock.is_none() {
                self.research.expression_clock = Some(ExpressionClock {
                    rate: f64::from(
                        self.beat
                            .last_phase_dot
                            .unwrap_or(self.beat.intrinsic_rate_hz),
                    ),
                    score: expression.score(start as f64 / f64::from(fs)),
                    phase: self.beat.phase,
                    first_gate: if self.beat.has_gate {
                        self.beat.gate_index + 1
                    } else {
                        0
                    },
                    first_phase: if self.beat.last_phase_dot.is_some()
                        && self.beat.phase.fract() == 0.0
                        && self.beat.last_cross_phase != Some(self.beat.phase)
                    {
                        self.beat.phase
                    } else {
                        self.beat.phase.floor() + 1.0
                    },
                });
            }
            if let Some((ratio, points)) = &mut subdivisions {
                let clock = self
                    .research
                    .expression_clock
                    .as_ref()
                    .expect("frozen score clock");
                let phase = clock.phase
                    + clock.rate * (expression.score(start as f64 / f64::from(fs)) - clock.score);
                let coordinate = clock.first_gate as f64 + phase - clock.first_phase;
                let mut k = (coordinate * f64::from(*ratio)).ceil();
                loop {
                    let gate = k / f64::from(*ratio);
                    let tick = self
                        .expression_gate_tick(gate, fs)
                        .expect("frozen score clock");
                    if tick >= end {
                        break;
                    }
                    if tick >= start && gate >= 0.0 {
                        points.push(CandidatePoint {
                            tick,
                            gate: gate.floor() as u64,
                        });
                    }
                    k += 1.0;
                }
            }
            loop {
                let gate = if self.beat.has_gate {
                    self.beat.gate_index + 1
                } else {
                    0
                };
                let tick = self
                    .expression_gate_tick(gate as f64, fs)
                    .expect("frozen score clock");
                if tick >= end {
                    break;
                }
                self.beat.has_gate = true;
                self.beat.gate_index = gate;
                if tick >= start {
                    out.push(CandidatePoint { tick, gate });
                }
            }
            let clock = self
                .research
                .expression_clock
                .as_ref()
                .expect("frozen score clock");
            self.beat.phase = clock.phase
                + clock.rate * (expression.score(end as f64 / f64::from(fs)) - clock.score);
            return;
        }
        let cycle = self.beat.phase.floor();
        let before = out.len();
        self.beat
            .gather_subdivided(fs, interval, beat, out, subdivisions);
        if self.motion.is_some() {
            // A heard phase can put a gate exactly at the right edge. The f32
            // crossing estimate may round past it while f64 phase reaches it.
            // Leave that unissued gate for the start of the next hop.
            let next = cycle + (out.len() - before) as f64 + 1.0;
            self.beat.phase = self.beat.phase.min(next.next_down());
        }
    }
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub(crate) struct ParticipationPrediction {
    pub(crate) issued_frame: u64,
    pub(crate) onset_frame: u64,
    pub(crate) forecast_observed_frame: u64,
    pub(crate) target_start_frame: u64,
    pub(crate) target_end_frame: u64,
    pub(crate) pred_continuation_habitat_band_energy: [f32; 3],
}

/// Public as the payload of PhonationClock; observations remain crate-internal.
pub struct ParticipationClock {
    pub(crate) rhythm: Option<crate::life::rhythm_follower::HeardRhythm>,
    pub(super) adoption_candidate: Option<Tick>,
    pub(super) initial_hold_on: Option<Tick>,
    #[cfg(feature = "research")]
    pub(super) listen_first: bool,
    pub(super) base_rate_hz: f32,
    pub(super) coupling: f32,
    pub(super) flow_depth: f32,
    pub(crate) hop_frames: u64,
    pub(super) steady: bool,
    pub(super) seed: u64,
    /// Candidate (research words `move_along` and `gather_moves`): the moving body
    /// that the composer gives the Voice.
    pub(crate) moving_body: Option<crate::life::temporal_participation::MovingBody>,
    pub(crate) policy: Option<TemporalParticipation>,
    pub(super) forecast: Option<TemporalForecast>,
    pub(super) outcome_forecast: Option<TemporalForecast>,
    pub(super) pending_prediction: Option<ParticipationPrediction>,
    pub(super) issued_predictions: Vec<ParticipationPrediction>,
    pub(super) own_profile: [f32; 3],
    pub(super) hold_theta: f32,
    pub(super) adsr: Option<crate::life::sound::ToneAdsr>,
    pub(super) comparison: clock_onset::ClockOnset,
    pub(crate) gate_index: u64,
}

impl ParticipationClock {
    pub(super) fn candidate(
        &mut self,
        ctx: &CoreTickCtx,
        cursor: Tick,
        allowed: bool,
        arrival: Option<&ArrivalContext<'_>>,
        shape: Option<&mut crate::life::shape_policy::ShapePolicy>,
    ) -> Option<CandidatePoint> {
        if !ctx.fs.is_finite() || ctx.fs < 1.0 {
            return None;
        }
        assert!(
            self.hop_frames > 0,
            "participation requires the configured hop length"
        );
        let policy = self.policy.get_or_insert_with(|| {
            let mut policy = TemporalParticipation::new(
                ctx.fs as u32,
                self.base_rate_hz,
                self.coupling,
                ctx.now_tick,
                self.seed,
                self.hop_frames,
            );
            policy.set_flow_depth(self.flow_depth);
            policy.set_steady(self.steady);
            policy.set_body(self.moving_body, self.seed);
            #[cfg(feature = "research")]
            if self.listen_first
                && let Some(heard) = &self.rhythm
            {
                policy.recall_attacks(&heard.shared, ctx.now_tick, self.hop_frames);
            }
            policy
        });
        if let Some(at) = self.initial_hold_on.take() {
            policy.register_initial_hold(at);
        }
        policy.listen_for_rhythm(self.rhythm.as_ref().filter(|_| !self.steady));
        if policy.needs_forecast(cursor, ctx.frame_end) {
            policy.update_reference(cursor, self.forecast.as_ref());
        }
        policy.set_overlap(0.8, self.own_profile);
        policy.set_sound_duration(self.hold_theta / self.base_rate_hz, self.adsr);
        self.comparison.apply(policy);
        let extra = self.adoption_candidate.take();
        #[cfg(feature = "research")]
        if self.listen_first && !policy.prepare_body_entry(cursor, ctx.frame_end) {
            return None;
        }
        let tick = policy.candidate_with_shape(
            cursor,
            ctx.frame_end,
            allowed,
            self.forecast.as_ref(),
            arrival,
            extra,
            shape.filter(|shape| shape.enabled),
        )?;
        self.pending_prediction = self.outcome_forecast.as_ref().and_then(|forecast| {
            let (start, end, energy) = forecast.energy_window_after(tick)?;
            Some(ParticipationPrediction {
                issued_frame: ctx.now_tick,
                onset_frame: tick,
                forecast_observed_frame: forecast.observed_frame(),
                target_start_frame: start,
                target_end_frame: end,
                pred_continuation_habitat_band_energy: energy,
            })
        });
        Some(CandidatePoint {
            tick,
            gate: self.gate_index,
        })
    }

    pub(super) fn resolve(&mut self, tick: Tick, sounded: bool) {
        self.policy
            .as_mut()
            .expect("selected participation candidate")
            .resolve(tick, sounded);
        // Gathering can defer entry. Only an actual onset releases the clock.
        #[cfg(feature = "research")]
        if sounded {
            self.listen_first = false;
        }
        // A scheduled onset is an intention; its acoustic outcome is observed later.
        if let Some(prediction) = self.pending_prediction.take()
            && sounded
        {
            self.issued_predictions.push(prediction);
        }
        self.gate_index = self.gate_index.saturating_add(1);
    }
}

// Keep coupling clocks inline to avoid an extra allocation per Voice.
#[allow(clippy::large_enum_variant)]
pub enum PhonationClock {
    None,
    Coupling(CouplingClock),
    Participation(Box<ParticipationClock>),
    #[cfg(test)]
    Custom(Box<dyn FnMut(&CoreTickCtx, &mut Vec<CandidatePoint>) + Send>),
}

impl PhonationClock {
    pub(crate) fn intrinsic_period_sec(&self) -> Option<f64> {
        let rate = match self {
            Self::Coupling(c) => c.beat.intrinsic_rate_hz,
            Self::Participation(c) => c.base_rate_hz,
            _ => return None,
        };
        (rate.is_finite() && rate > 0.).then(|| 1. / f64::from(rate))
    }
    #[cfg(test)]
    pub(crate) fn opportunity(
        &self,
        ctx: &CoreTickCtx,
    ) -> Option<crate::life::action_candidates::Opportunity> {
        use crate::life::action_candidates::{Opportunity, OpportunityBasis};
        if !ctx.fs.is_finite() || ctx.fs <= 0.0 || ctx.frame_end <= ctx.now_tick {
            return None;
        }
        let (at, basis) = match self {
            Self::Participation(clock) => return clock.policy.as_ref()?.opportunity(ctx.now_tick),
            Self::Coupling(clock) => {
                let (_, phase_dot, my_frac) = clock.velocity_from_rhythms(&ctx.rhythms);
                let crossing =
                    ctx.now_tick as f64 + (1.0 - my_frac as f64) / phase_dot as f64 * ctx.fs as f64;
                if !crossing.is_finite() || crossing.round() >= Tick::MAX as f64 {
                    return None;
                }
                let at = if crossing < ctx.frame_end as f64 {
                    (crossing.round() as Tick).clamp(ctx.now_tick, ctx.frame_end - 1)
                } else {
                    crossing.round() as Tick
                };
                (at, OpportunityBasis::CouplingProjection)
            }
            Self::None => return None,
            #[cfg(test)]
            Self::Custom(_) => return None,
        };
        Some(Opportunity {
            issued_at: ctx.now_tick,
            at,
            basis,
        })
    }

    pub fn gather_candidates(&mut self, ctx: &CoreTickCtx, out: &mut Vec<CandidatePoint>) {
        match self {
            PhonationClock::None => {}
            PhonationClock::Coupling(clock) => {
                clock.gather_candidates_impl(ctx, out);
            }
            PhonationClock::Participation(clock) => {
                clock.hop_frames = ctx.frame_end.saturating_sub(ctx.now_tick);
                let mut cursor = ctx.now_tick;
                while let Some(candidate) = clock.candidate(ctx, cursor, false, None, None) {
                    clock.resolve(candidate.tick, false);
                    cursor = candidate.tick.saturating_add(1);
                    out.push(candidate);
                }
            }
            #[cfg(test)]
            PhonationClock::Custom(f) => f(ctx, out),
        }
    }

    /// Nominal tick spacing used to extend the duration grid.
    pub(super) fn fixed_period_ticks(&self, fs: f32) -> Option<f64> {
        match self {
            PhonationClock::Coupling(clock) => clock.nominal_period_ticks(fs),
            PhonationClock::Participation(clock) => Some(fs as f64 / clock.base_rate_hz as f64),
            _ => None,
        }
    }

    pub(crate) fn from_config(config: &PhonationClockConfig, seed: u64) -> Self {
        match config {
            PhonationClockConfig::None => PhonationClock::None,
            PhonationClockConfig::Coupling {
                coupling,
                base_rate_hz,
                flow_depth,
                microtiming,
            } => PhonationClock::Coupling(CouplingClock::new(
                *coupling,
                *base_rate_hz,
                *flow_depth,
                *microtiming,
                seed,
            )),
            PhonationClockConfig::Participation {
                coupling,
                base_rate_hz,
                flow_depth,
                steady,
            } => Self::Participation(Box::new(ParticipationClock {
                rhythm: None,
                hop_frames: 0,
                adoption_candidate: None,
                initial_hold_on: None,
                #[cfg(feature = "research")]
                listen_first: false,
                base_rate_hz: if base_rate_hz.is_finite() {
                    base_rate_hz.clamp(0.01, MAX_ONSET_RATE_HZ)
                } else {
                    1.0
                },
                coupling: sanitize01(*coupling),
                flow_depth: sanitize01(*flow_depth),
                steady: *steady && *flow_depth == 0.0,
                seed,
                moving_body: None,
                policy: None,
                forecast: None,
                own_profile: [0.0; 3],
                outcome_forecast: None,
                pending_prediction: None,
                issued_predictions: Vec::new(),
                hold_theta: 1.0,
                adsr: None,
                comparison: Default::default(),
                gate_index: 0,
            })),
        }
    }
}

#[cfg(test)]
mod motion_tests {
    use super::*;

    #[test]
    fn a_gate_on_the_hop_boundary_belongs_to_the_next_hop() {
        let rhythms = MeterState::default();
        let mut clock = CouplingClock::new(0.95, 2.0, 0.0, 0.0, 1);
        clock.listen_first(0.5);
        clock.beat.phase = 1.0 - 512.0 / 24_000.0;
        let mut out = Vec::new();
        clock.gather_rhythm(48_000.0, 0, 512, &rhythms, &mut out);
        assert!(out.is_empty());
        clock.gather_rhythm(48_000.0, 512, 1024, &rhythms, &mut out);
        assert_eq!(out, [CandidatePoint { tick: 512, gate: 0 }]);
    }

    #[test]
    fn hearing_a_nearby_attack_neither_skips_nor_replays_a_gate() {
        let rhythms = MeterState::default();
        for (phase, age_sec, count) in [(0.99, 0.02, 1), (0.01, -0.02, 0)] {
            let mut clock = CouplingClock::new(0.95, 2.0, 0.0, 0.0, 1);
            clock.listen_first(0.5);
            clock.beat.phase = phase;
            clock.hear_attack(age_sec, rhythms.beat);
            let mut out = Vec::new();
            clock.gather_rhythm(48_000.0, 0, 4_800, &rhythms, &mut out);
            assert_eq!(out.len(), count);
        }
    }

    #[test]
    fn still_voice_waits_for_sound_and_keeps_its_offset() {
        let fs = 48_000.0;
        let silence = MeterState::default();
        let mut confident = silence;
        confident.beat.freq_hz = 2.0;
        confident.beat.confidence = 1.0;
        for (offset, expected) in [(0.0, 24_000), (0.5, 12_000)] {
            let mut clock = CouplingClock::new(0.95, 2.0, 0.0, offset, 1);
            clock.listen_first(1.0);
            let mut out = Vec::new();
            // A confirmed meter alone cannot start the Voice.
            clock.gather_rhythm(fs, 0, 49_200, &confident, &mut out);
            assert!(out.is_empty());
            // At 1.025 s we learn of an attack at 1 s, with no confirmed beat.
            clock.hear_attack(0.025, silence.beat);
            clock.gather_rhythm(fs, 49_200, 73_200, &silence, &mut out);
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].tick, 48_000 + expected);
            out.clear();
            for start in (73_200..553_200).step_by(480) {
                clock.gather_rhythm(fs, start, start + 480, &silence, &mut out);
            }
            assert!(out.last().is_some_and(|point| point.tick < 480_000));
        }
    }
}

#[cfg(test)]
#[cfg(feature = "research")]
mod expression_tests {
    use super::*;
    use crate::scenario::expression::Expression;

    #[test]
    fn expression_rounds_a_positive_half_sample_up() {
        let mut clock = CouplingClock::new(1.0, 2.0, 0.0, 0.0, 21);
        clock.research.expression = Some(Expression {
            start: 0.0,
            end: 1.0,
            arch: 0.0,
            ritard: 0.0,
            position: (0, 0),
            from_profile: false,
        });
        clock.research.expression_clock = Some(ExpressionClock {
            rate: 2.0,
            score: 0.5 / 48000.0,
            phase: 0.0,
            first_gate: 0,
            first_phase: 0.0,
        });
        assert_eq!(clock.expression_gate_tick(0.0, 48000.0), Some(1));
    }

    #[test]
    fn expression_emits_an_unconsumed_crossing_exactly_at_entry_once() {
        let mut clock = CouplingClock::new(1.0, 2.0, 0.0, 0.0, 21);
        clock.beat.phase = 2.0;
        clock.beat.last_phase_dot = Some(2.0);
        clock.beat.last_cross_phase = Some(1.0);
        clock.beat.has_gate = true;
        clock.beat.gate_index = 1;
        clock.research.expression = Some(Expression {
            start: 1.0,
            end: 2.0,
            arch: 0.0,
            ritard: 1.0,
            position: (0, 0),
            from_profile: false,
        });
        let mut points = Vec::new();
        let rhythms = MeterState::default();
        clock.gather_rhythm(48000.0, 48000, 48512, &rhythms, &mut points);
        clock.gather_rhythm(48000.0, 48512, 49024, &rhythms, &mut points);
        assert_eq!(points.len(), 1);
        assert_eq!(points[0].tick, 48000);
        assert_eq!(points[0].gate, 2);
    }

    #[test]
    fn expression_freezes_phase_pull_maps_crossings_and_fractional_offs() {
        let fs = 48000.0;
        let e = Expression {
            start: 1.0,
            end: 5.0,
            arch: 0.0,
            ritard: 1.0,
            position: (0, 0),
            from_profile: false,
        };
        let mut clock = CouplingClock::new(1.0, 2.0, 0.8, 0.0, 21);
        clock.research.expression = Some(e);
        clock.beat.phase = 0.25;
        clock.beat.last_phase_dot = Some(2.5);
        let mut points = Vec::new();
        clock.gather_rhythm(fs, 48000, 48512, &MeterState::default(), &mut points);
        assert!(points.is_empty());
        let frozen_intrinsic = clock.beat.intrinsic_rate_hz;
        let first = e.performance(1.0 + 0.75 / 2.5);
        let off = clock.expression_gate_tick(2.5, fs).unwrap();
        assert_eq!(
            off,
            (e.performance(1.0 + (0.75 + 2.5) / 2.5) * 48000.0).round() as u64
        );
        let mut rhythms = MeterState::default();
        rhythms.beat.freq_hz = 20.0;
        rhythms.beat.confidence = 1.0;
        for now in (48512..(e.performance(5.0) * 48000.0) as u64 + 512).step_by(512) {
            clock.gather_rhythm(fs, now, now + 512, &rhythms, &mut points);
        }
        assert_eq!(points[0].tick, (first * 48000.0).round() as u64);
        for (i, p) in points.iter().enumerate() {
            assert_eq!(
                p.tick,
                (e.performance(1.0 + (0.75 + i as f64) / 2.5) * 48000.0).round() as u64
            );
        }
        assert_eq!(clock.beat.intrinsic_rate_hz, frozen_intrinsic);
        assert_eq!(clock.research.expression_clock.as_ref().unwrap().rate, 2.5);
    }

    #[test]
    fn expression_birth_uses_initialized_rate_and_does_not_copy_parent_phase() {
        let e = Expression {
            start: 0.0,
            end: 5.0,
            arch: 0.0,
            ritard: 1.0,
            position: (0, 0),
            from_profile: false,
        };
        let mut clock = CouplingClock::new(0.9, 2.0, 0.8, 0.2, 21);
        let rate = clock.beat.intrinsic_rate_hz;
        let phase = clock.beat.phase;
        clock.research.expression = Some(e);
        clock.gather_rhythm(
            48000.0,
            48000,
            48512,
            &MeterState::default(),
            &mut Vec::new(),
        );
        let frozen = clock.research.expression_clock.as_ref().unwrap();
        assert_eq!(frozen.rate, f64::from(rate));
        assert_eq!(frozen.phase, phase);
        assert_eq!(frozen.score, e.score(1.0));
    }
}
