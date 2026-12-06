//! Single chronological actuator for sustained participation.
//!
//! Unifies continuous glide (`Connect`), discrete deferred/bounded reattack
//! (`Attack`), `ShapePolicy` persistence, `TiePolicy` same-pitch holding,
//! `ParticipationSpan` readout, and sample-ordered deferred pitch decisions
//! (`own_sequence` / `melodic_continuity`) into one hop pass.

use super::*;
#[cfg(feature = "research")]
use crate::life::own_sequence::{ExecutionKind, ExecutionRecord};
use crate::life::shape_policy::Shape;

impl Voice {
    fn clear_shape_before(&mut self, at: Tick) {
        // Release leaves the pending pitch unchanged without the private policy.
        debug_assert!(self.phonation_engine.shape.as_mut().is_some());
        let Some(shape) = self.phonation_engine.shape.as_mut() else {
            return;
        };
        if shape.clear_before(at) {
            self.participation_pitch.pending = None;
        }
    }

    fn materialize_participation_on(
        &mut self,
        index: usize,
        pitch: &mut f32,
        target_amp: f32,
        consume_pending: bool,
        out: &mut PhonationBatch,
    ) {
        let event = self.phonation_scratch.events[index];
        if consume_pending
            && event.participation_onset
            && let Some(target) = self.participation_pitch.pending.take()
        {
            *pitch = target;
        }
        let tone = ToneSpec::from_event(
            event,
            pitch.exp2(),
            target_amp,
            Some(Tick::MAX),
            self.body_snapshot(),
            self.drone_sway.spec(),
            self.voice_adsr,
        );
        self.participation_pitch.last_onset_log2 = Some(tone.freq_hz.log2());
        out.tones.push(tone);
    }

    #[allow(clippy::too_many_arguments)]
    fn drain_participation_ons(
        &mut self,
        on_index: &mut usize,
        pitch: &mut f32,
        amp: f32,
        until: Tick,
        consume_pending: bool,
        use_shape_policy: bool,
        out: &mut PhonationBatch,
    ) {
        while *on_index < self.phonation_scratch.events.len() {
            if use_shape_policy {
                let at = self.phonation_scratch.events[*on_index].onset_tick;
                self.clear_shape_before(at);
            }
            self.materialize_participation_on(*on_index, pitch, amp, consume_pending, out);
            *on_index += 1;
        }
        if use_shape_policy {
            self.clear_shape_before(until);
            debug_assert!(self.phonation_engine.shape.as_mut().is_some());
            if let Some(shape) = self.phonation_engine.shape.as_mut() {
                shape.finish_segment();
            }
        }
    }

    /// Classify one pitch adoption into either continuous `Connect` (glide) or
    /// discrete `Attack` (pending pitch for the next sounded opportunity).
    fn classify_participation_adoption(
        &mut self,
        m: Rearticulation,
        pitch: f32,
        bounded_or_shaped: bool,
        use_shape_policy: bool,
        tied: bool,
        space: Option<&Log2Space>,
    ) {
        if !bounded_or_shaped {
            self.participation_pitch.pending = Some(m.pitch_log2);
            return;
        }
        debug_assert!(space.is_some(), "pitch adoption needs the current grid");
        // Release drops an adoption without a grid and keeps the processed pitch.
        let Some(space) = space else {
            return;
        };
        let reference = self.participation_pitch.last_onset_log2.unwrap_or(pitch);
        let base = select_pitch_application(
            &self.effective_control.pitch,
            Some((space, reference, m.pitch_log2)),
        );
        let glide = if use_shape_policy {
            let locked = match &self.phonation_engine.clock {
                PhonationClock::Participation(c) => c
                    .policy
                    .as_ref()
                    .is_some_and(|p| p.articulation_persistence_planned()),
                _ => false,
            };
            debug_assert!(self.phonation_engine.shape.as_mut().is_some());
            let Some(shape) = self.phonation_engine.shape.as_mut() else {
                return;
            };
            if !tied || shape.enabled {
                shape.propose(
                    if base == PitchApplyMode::Glide {
                        Shape::Connect
                    } else {
                        Shape::Base
                    },
                    m.at,
                    locked,
                );
            }
            let connect = ((!tied || shape.enabled) && shape.state == Shape::Connect)
                || base == PitchApplyMode::Glide;
            self.clear_shape_before(m.at);
            connect
        } else {
            base == PitchApplyMode::Glide
        };
        if glide {
            self.participation_pitch.pending = None;
            self.participation_pitch.glide_target = Some(m.pitch_log2);
            self.participation_pitch.adoption_application = PitchApplyMode::Glide;
        } else {
            self.participation_pitch.pending = Some(m.pitch_log2);
            self.participation_pitch.glide_target = None;
            self.participation_pitch.adoption_application = base;
        }
    }

    fn sync_segment_policy(&mut self, at: Tick, current_log2: f32, next_log2: f32, tied: bool) {
        if tied
            && let Some(tie) = self
                .phonation_engine
                .shape
                .as_mut()
                .and_then(|s| s.tie.as_mut())
        {
            tie.pending_pitch = self.participation_pitch.pending.is_some();
        }
        self.phonation_engine
            .set_span_pitch(at, current_log2.exp2(), next_log2.exp2());
    }

    fn emit_glide_update(
        &self,
        at: Tick,
        pitch_log2: f32,
        on_index: usize,
        previous_tone: Option<ToneId>,
        same_on: bool,
        out: &mut PhonationBatch,
    ) {
        if same_on {
            return;
        }
        let tone = on_index
            .checked_sub(1)
            .map(|i| self.phonation_scratch.events[i].tone_id)
            .or(previous_tone);
        let tone = Self::surviving_tone(tone, self.phonation_engine.tracks_tails(), &out.cmds, at);
        if let Some(tone_id) = tone {
            out.cmds.push(ToneCmd::Update {
                tone_id,
                at_tick: Some(at),
                update: ToneUpdate {
                    target_freq_hz: Some(pitch_log2.exp2()),
                    ..Default::default()
                },
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_participation(
        &mut self,
        ctx: &CoreTickCtx,
        state: &CoreState,
        consonance: f32,
        target_amp: f32,
        arrival: Option<&crate::life::arrival_cost::ArrivalContext<'_>>,
        space: Option<&Log2Space>,
        #[cfg(feature = "research")] sequence_field: Option<&Landscape>,
        out: &mut PhonationBatch,
    ) {
        #[cfg(feature = "research")]
        let mut deferred_seq = (self.sequence_control.is_some()
            && self.effective_control.supports_own_sequence())
        .then(|| self.sequence_control.take().expect("sequence control"));

        #[cfg(feature = "research")]
        if let Some(d) = deferred_seq.as_mut()
            && d.missing
        {
            d.events.push(ExecutionRecord {
                voice_id: self.id,
                generation: self.metadata.generation,
                tone_id: 0,
                kind: ExecutionKind::Missing,
                sample: ctx.now_tick,
                available_at: ctx.now_tick,
                execution_sequence: 0,
                frequency_hz: None,
                strength: None,
            });
            d.missing = false;
        }

        #[cfg(feature = "research")]
        let sequence_active = deferred_seq.is_some();
        #[cfg(not(feature = "research"))]
        let sequence_active = false;
        let deferred = self.defers_participation_pitch();
        let bounded = deferred
            && self.participation_pitch.application == PitchApplyMode::Rearticulate
            && (self.effective_control.pitch.rearticulate_above_cents > 0.0
                || self.participation_pitch.glide_target.is_some());
        if let Some(shape) = self.phonation_engine.shape.as_mut() {
            if sequence_active {
                shape.enabled = false;
                if let Some(tie) = shape.tie.as_mut() {
                    tie.enabled = true;
                }
            } else if let Some(tie) = shape.tie.as_mut() {
                tie.enabled = deferred;
                shape.enabled = deferred
                    && self.participation_pitch.application == PitchApplyMode::Rearticulate
                    && self.effective_control.pitch.rearticulate_above_cents > 0.0
                    && shape.retention_active;
            } else {
                shape.enabled = deferred
                    && self.participation_pitch.application == PitchApplyMode::Rearticulate
                    && self.effective_control.pitch.rearticulate_above_cents > 0.0;
            }
        }
        let use_shape_policy = !sequence_active
            && self
                .phonation_engine
                .shape
                .as_ref()
                .is_some_and(|s| s.enabled || s.tie.as_ref().is_some_and(|t| t.enabled));
        let tied = self
            .phonation_engine
            .shape
            .as_ref()
            .is_some_and(|s| s.tie.as_ref().is_some_and(|t| t.enabled));
        let bounded_or_shaped =
            !sequence_active && (bounded || (use_shape_policy && (!tied || bounded)));

        if !sequence_active {
            // Release drops out-of-hop control samples before sound production.
            self.participation_pitch.steps.retain(|step| {
                let in_hop = step.at >= ctx.now_tick && step.at < ctx.frame_end;
                debug_assert!(in_hop);
                in_hop
            });
        }

        let previous_tone = self.active_render_notes.last().map(|n| n.tone_id);
        let mut pitch = if !deferred && !sequence_active {
            self.participation_pitch
                .steps
                .first()
                .map_or(self.body.base_freq_hz().log2(), |s| s.before_log2)
        } else {
            self.body.base_freq_hz().log2()
        };

        self.prepare_participation_hop(ctx, state, pitch, out);

        let mut on_index = 0;
        let mut m_index = 0;
        #[cfg(feature = "research")]
        let mut cmd_cursor = 0;
        #[cfg(feature = "research")]
        let mut tone_cursor = 0;
        if !sequence_active {
            self.drain_participation_ons(
                &mut on_index,
                &mut pitch,
                target_amp,
                ctx.now_tick,
                deferred,
                use_shape_policy,
                out,
            );
        }

        let tau = self.effective_control.pitch.pitch_glide_tau_sec.max(0.0);
        if state.is_alive || sequence_active {
            let mut cursor = ctx.now_tick;
            #[cfg(feature = "research")]
            let step_count = deferred_seq
                .as_ref()
                .map_or(self.participation_pitch.steps.len(), |d| d.used);

            #[cfg(not(feature = "research"))]
            let step_count = self.participation_pitch.steps.len();
            for step_index in 0..step_count {
                #[cfg(not(feature = "research"))]
                let (step_at, step_dt, step_target_log2) = {
                    let s = self.participation_pitch.steps[step_index];
                    (s.at, s.dt, s.target_log2)
                };
                #[cfg(feature = "research")]
                let (step_at, step_dt, step_target_log2) = match deferred_seq.as_ref() {
                    Some(d) => {
                        let s = &d.steps[step_index];
                        if s.at < ctx.now_tick || s.at >= ctx.frame_end {
                            continue;
                        }
                        (s.at, s.dt, 0.0)
                    }
                    None => {
                        let s = self.participation_pitch.steps[step_index];
                        (s.at, s.dt, s.target_log2)
                    }
                };

                if cursor < step_at {
                    let segment = self.phonation_segment(ctx, cursor, step_at);
                    self.phonation_engine.set_adoption_candidate(
                        (!deferred && !sequence_active)
                            .then(|| {
                                self.participation_pitch
                                    .rearticulations
                                    .iter()
                                    .find(|m| m.at >= cursor)
                                    .map(|m| m.at)
                            })
                            .flatten(),
                    );
                    let next_p = if !deferred && !sequence_active {
                        self.participation_pitch
                            .rearticulations
                            .iter()
                            .find(|m| m.at == segment.now_tick)
                            .map_or(pitch, |m| m.pitch_log2)
                    } else {
                        self.participation_pitch.pending.unwrap_or(pitch)
                    };
                    self.sync_segment_policy(segment.now_tick, pitch, next_p, tied);
                    self.tick_participation_segment(&segment, state, arrival, out);
                    self.drain_participation_ons(
                        &mut on_index,
                        &mut pitch,
                        target_amp,
                        step_at - 1,
                        deferred,
                        use_shape_policy,
                        out,
                    );
                    #[cfg(feature = "research")]
                    if let Some(d) = deferred_seq.as_mut() {
                        self.body.set_pitch_log2(pitch);
                        {
                            self.consume_sequence_execution(
                                d,
                                out,
                                &mut cmd_cursor,
                                &mut tone_cursor,
                                step_at,
                            );
                        }
                    }
                }

                #[cfg(feature = "research")]
                if let Some(d) = deferred_seq.as_mut() {
                    let step = &d.steps[step_index];
                    // The preceding segment has committed every onset strictly before this decision.
                    if let Some(field) = sequence_field {
                        self.control_tick = Some(step.at);
                        let live_pitch = std::mem::replace(
                            &mut self.effective_control.pitch,
                            step.pitch.clone(),
                        );
                        self.pitch_ctl.apply_control(&step.pitch);
                        self.decide_pitch_from_frequency(
                            step.current_freq,
                            &step.rhythms,
                            step.dt,
                            field,
                            &step.neighbors,
                            &step.salience,
                            step.pressure,
                        );
                        self.effective_control.pitch = live_pitch;
                        if let Some(adoption) = self.participation_pitch.rearticulations.last()
                            && adoption.at == step.at
                        {
                            self.participation_pitch.pending = Some(adoption.pitch_log2);
                        }
                    }
                }
                if !sequence_active && deferred {
                    while m_index < self.participation_pitch.rearticulations.len()
                        && self.participation_pitch.rearticulations[m_index].at <= step_at
                    {
                        let m = self.participation_pitch.rearticulations[m_index];
                        self.classify_participation_adoption(
                            m,
                            pitch,
                            bounded_or_shaped,
                            use_shape_policy,
                            tied,
                            space,
                        );
                        m_index += 1;
                    }
                }

                let segment = self.phonation_segment(ctx, step_at, step_at.saturating_add(1));
                self.phonation_engine.set_adoption_candidate(
                    (!deferred && !sequence_active)
                        .then(|| {
                            self.participation_pitch
                                .rearticulations
                                .iter()
                                .find(|m| m.at >= step_at)
                                .map(|m| m.at)
                        })
                        .flatten(),
                );
                let (at_pitch, next_pitch) = if !deferred && !sequence_active {
                    let glided = Self::glide_pitch(pitch, step_target_log2, step_dt, tau);
                    let next = self
                        .participation_pitch
                        .rearticulations
                        .iter()
                        .find(|m| m.at == step_at)
                        .map_or(glided, |m| m.pitch_log2);
                    (glided, next)
                } else {
                    let at_p = self
                        .participation_pitch
                        .glide_target
                        .map_or(pitch, |target| {
                            Self::glide_pitch(pitch, target, step_dt, tau)
                        });
                    (at_p, self.participation_pitch.pending.unwrap_or(at_p))
                };
                self.sync_segment_policy(segment.now_tick, at_pitch, next_pitch, tied);
                self.tick_participation_segment(&segment, state, arrival, out);

                let same_on = self
                    .phonation_scratch
                    .events
                    .get(on_index)
                    .is_some_and(|e| e.onset_tick == step_at);
                if !deferred && !sequence_active {
                    let adoption = self
                        .participation_pitch
                        .rearticulations
                        .iter()
                        .find(|m| m.at == step_at);
                    pitch = if same_on && adoption.is_some() {
                        step_target_log2
                    } else {
                        at_pitch
                    };
                    self.emit_glide_update(step_at, pitch, on_index, previous_tone, same_on, out);
                } else if self.participation_pitch.glide_target.is_some() {
                    pitch = at_pitch;
                    self.emit_glide_update(step_at, pitch, on_index, previous_tone, same_on, out);
                }

                self.drain_participation_ons(
                    &mut on_index,
                    &mut pitch,
                    target_amp,
                    step_at,
                    deferred,
                    use_shape_policy,
                    out,
                );
                cursor = step_at.saturating_add(1);
                #[cfg(feature = "research")]
                if let Some(d) = deferred_seq.as_mut() {
                    self.body.set_pitch_log2(pitch);
                    {
                        self.consume_sequence_execution(
                            d,
                            out,
                            &mut cmd_cursor,
                            &mut tone_cursor,
                            cursor,
                        );
                    }
                }
            }

            if cursor < ctx.frame_end {
                let segment = self.phonation_segment(ctx, cursor, ctx.frame_end);
                self.phonation_engine.set_adoption_candidate(None);
                let next_p = if !deferred && !sequence_active {
                    pitch
                } else {
                    self.participation_pitch.pending.unwrap_or(pitch)
                };
                self.sync_segment_policy(segment.now_tick, pitch, next_p, tied);
                self.tick_participation_segment(&segment, state, arrival, out);
                self.drain_participation_ons(
                    &mut on_index,
                    &mut pitch,
                    target_amp,
                    ctx.frame_end - 1,
                    deferred,
                    use_shape_policy,
                    out,
                );
            }

            if !sequence_active && deferred {
                if bounded_or_shaped {
                    // Release keeps the processed pitch; hop cleanup drops unmatched adoptions.
                    debug_assert_eq!(m_index, self.participation_pitch.rearticulations.len());
                } else if let Some(adoption) = self
                    .participation_pitch
                    .rearticulations
                    .get(m_index..)
                    .and_then(|ms| ms.last())
                {
                    self.participation_pitch.pending = Some(adoption.pitch_log2);
                }
            }
            if state.is_alive || sequence_active {
                self.body.set_pitch_log2(pitch);
            }
        } else {
            self.participation_pitch.pending = None;
            self.participation_pitch.glide_target = None;
        }

        #[cfg(feature = "research")]
        if let Some(d) = deferred_seq.as_mut() {
            {
                self.consume_sequence_execution(
                    d,
                    out,
                    &mut cmd_cursor,
                    &mut tone_cursor,
                    ctx.frame_end,
                );
            }
            self.pitch_ctl.apply_control(&self.effective_control.pitch);
        }
        self.apply_phonation_onsets(consonance, out);
        self.update_surviving_render_notes(ctx.now_tick, target_amp, out);
        #[cfg(feature = "research")]
        if let Some(mut d) = deferred_seq {
            {
                self.consume_sequence_execution(
                    &mut d,
                    out,
                    &mut cmd_cursor,
                    &mut tone_cursor,
                    ctx.frame_end,
                );
            }
            d.used = 0;
            d.recorded_end = Some(ctx.frame_end);
            {
                self.sequence_control = Some(d);
            }
        }
        self.finish_participation_batch(out);
    }

    /// Post-tick chronological event materialization for synthetic unit tests
    /// that inject `phonation_scratch.events`, `steps`, and `rearticulations`
    /// directly without running the clock.
    #[cfg(test)]
    pub(super) fn materialize_participation_events(
        &mut self,
        state: &CoreState,
        consonance: f32,
        target_amp: f32,
        now: Tick,
        space: Option<&Log2Space>,
        out: &mut PhonationBatch,
    ) {
        let bounded = self.participation_pitch.application == PitchApplyMode::Rearticulate
            && (self.effective_control.pitch.rearticulate_above_cents > 0.0
                || self.participation_pitch.glide_target.is_some());
        let mut pitch = self.body.base_freq_hz().log2();
        let mut on_index = 0;
        let mut m_index = 0;
        let previous_tone = self.active_render_notes.last().map(|n| n.tone_id);
        let tau = self.effective_control.pitch.pitch_glide_tau_sec.max(0.0);
        if state.is_alive {
            for step_index in 0..self.participation_pitch.steps.len() {
                let step = self.participation_pitch.steps[step_index];
                while on_index < self.phonation_scratch.events.len()
                    && self.phonation_scratch.events[on_index].onset_tick < step.at
                {
                    self.materialize_participation_on(on_index, &mut pitch, target_amp, true, out);
                    on_index += 1;
                }
                while m_index < self.participation_pitch.rearticulations.len()
                    && self.participation_pitch.rearticulations[m_index].at <= step.at
                {
                    let m = self.participation_pitch.rearticulations[m_index];
                    self.classify_participation_adoption(m, pitch, bounded, false, false, space);
                    m_index += 1;
                }
                if let Some(target) = self.participation_pitch.glide_target {
                    pitch = Self::glide_pitch(pitch, target, step.dt, tau);
                    let same_on = self
                        .phonation_scratch
                        .events
                        .get(on_index)
                        .is_some_and(|e| e.onset_tick == step.at);
                    self.emit_glide_update(step.at, pitch, on_index, previous_tone, same_on, out);
                }
                while on_index < self.phonation_scratch.events.len()
                    && self.phonation_scratch.events[on_index].onset_tick <= step.at
                {
                    self.materialize_participation_on(on_index, &mut pitch, target_amp, true, out);
                    on_index += 1;
                }
            }
            while on_index < self.phonation_scratch.events.len() {
                let onset_tick = self.phonation_scratch.events[on_index].onset_tick;
                if !bounded {
                    while m_index < self.participation_pitch.rearticulations.len()
                        && self.participation_pitch.rearticulations[m_index].at <= onset_tick
                    {
                        self.participation_pitch.pending =
                            Some(self.participation_pitch.rearticulations[m_index].pitch_log2);
                        m_index += 1;
                    }
                }
                self.materialize_participation_on(on_index, &mut pitch, target_amp, true, out);
                on_index += 1;
            }
            if bounded {
                debug_assert_eq!(
                    m_index,
                    self.participation_pitch.rearticulations.len(),
                    "each adoption has a control sample"
                );
            } else if let Some(adoption) = self
                .participation_pitch
                .rearticulations
                .get(m_index..)
                .and_then(|ms| ms.last())
            {
                self.participation_pitch.pending = Some(adoption.pitch_log2);
            }
            self.body.set_pitch_log2(pitch);
        } else {
            self.participation_pitch.pending = None;
            self.participation_pitch.glide_target = None;
        }
        self.apply_phonation_onsets(consonance, out);
        self.update_surviving_render_notes(now, target_amp, out);
        self.finish_participation_batch(out);
    }
}

#[cfg(all(test, not(debug_assertions)))]
mod tests {
    use super::*;

    #[test]
    fn hop_fallback_missing_private_policy_keeps_pending_pitch_and_sound() {
        let mut v = Voice::spawn_from_control(
            VoiceControl::default(),
            LifecycleConfig::default(),
            2,
            0,
            VoiceMetadata::default(),
            48000.0,
            None,
            21,
        );
        let pending = Some(440.0f32.log2());
        v.participation_pitch.pending = pending;
        let pitch = v.body.base_freq_hz().log2();
        let mut processed_pitch = pitch;
        let mut index = 0;
        let mut out = PhonationBatch::default();
        for participation in [false, true] {
            v.phonation_engine.clock = if participation {
                PhonationEngine::from_config(
                    &crate::scenario::PhonationConfig {
                        clock: crate::scenario::PhonationClockConfig::Participation {
                            coupling: 0.8,
                            base_rate_hz: 2.0,
                            flow_depth: 0.0,
                            steady: false,
                        },
                        ..Default::default()
                    },
                    21,
                )
                .clock
            } else {
                PhonationClock::Custom(Box::new(|_, _| {}))
            };
            v.clear_shape_before(512);
            v.drain_participation_ons(
                &mut index,
                &mut processed_pitch,
                0.1,
                512,
                true,
                true,
                &mut out,
            );
            assert_eq!(v.participation_pitch.pending, pending);
            assert_eq!(processed_pitch.to_bits(), pitch.to_bits());
        }
    }
}
