use super::*;
use crate::life::own_sequence::{ExecutionKind, ExecutionRecord};
use crate::life::voice::sequence_execution::DeferredPitch;

pub(super) struct SequenceHop {
    control: Option<DeferredPitch>,
    cmd_cursor: usize,
    tone_cursor: usize,
}

impl SequenceHop {
    pub(super) fn begin(voice: &mut Voice, now: Tick) -> Self {
        let mut control = (voice.research.sequence_control.is_some()
            && voice.effective_control.supports_own_sequence())
        .then(|| {
            voice
                .research
                .sequence_control
                .take()
                .expect("sequence control")
        });

        if let Some(d) = control.as_mut()
            && d.missing
        {
            d.events.push(ExecutionRecord {
                voice_id: voice.id,
                generation: voice.metadata.generation,
                tone_id: 0,
                kind: ExecutionKind::Missing,
                sample: now,
                available_at: now,
                execution_sequence: 0,
                frequency_hz: None,
                strength: None,
            });
            d.missing = false;
        }
        Self {
            control,
            cmd_cursor: 0,
            tone_cursor: 0,
        }
    }

    pub(super) fn active(&self) -> bool {
        self.control.is_some()
    }

    pub(super) fn step_count(&self, native: usize) -> usize {
        self.control.as_ref().map_or(native, |control| control.used)
    }

    pub(super) fn step(
        &self,
        ctx: &CoreTickCtx,
        i: usize,
        native: impl FnOnce() -> (Tick, f32, f32),
    ) -> Option<(Tick, f32, f32)> {
        match &self.control {
            Some(deferred) => {
                let step = &deferred.steps[i];
                (step.at >= ctx.now_tick && step.at < ctx.frame_end)
                    .then_some((step.at, step.dt, 0.0))
            }
            None => Some(native()),
        }
    }

    pub(super) fn consume_until(
        &mut self,
        voice: &mut Voice,
        out: &PhonationBatch,
        at: Tick,
        pitch: Option<f32>,
    ) {
        if let Some(control) = &mut self.control {
            if let Some(pitch) = pitch {
                voice.body.set_pitch_log2(pitch);
            }
            voice.consume_sequence_execution(
                control,
                out,
                &mut self.cmd_cursor,
                &mut self.tone_cursor,
                at,
            );
        }
    }

    pub(super) fn decide(&self, voice: &mut Voice, step_index: usize, field: SequenceField<'_>) {
        if let Some(d) = self.control.as_ref() {
            let step = &d.steps[step_index];
            // The preceding segment has committed every onset strictly before this decision.
            if let Some(field) = field.0 {
                voice.control_tick = Some(step.at);
                let live_pitch =
                    std::mem::replace(&mut voice.effective_control.pitch, step.pitch.clone());
                voice.pitch_ctl.apply_control(&step.pitch);
                voice.decide_pitch_from_frequency(
                    step.current_freq,
                    &step.rhythms,
                    step.dt,
                    field,
                    &step.neighbors,
                    &step.salience,
                    step.pressure,
                );
                voice.effective_control.pitch = live_pitch;
                if let Some(adoption) = voice.participation_pitch.rearticulations.last()
                    && adoption.at == step.at
                {
                    voice.participation_pitch.pending = Some(adoption.pitch_log2);
                }
            }
        }
    }

    pub(super) fn finish_decisions(&mut self, voice: &mut Voice, out: &PhonationBatch, end: Tick) {
        self.consume_until(voice, out, end, None);
        if self.active() {
            voice
                .pitch_ctl
                .apply_control(&voice.effective_control.pitch);
        }
    }

    pub(super) fn restore(mut self, voice: &mut Voice, out: &PhonationBatch, end: Tick) {
        self.consume_until(voice, out, end, None);
        if let Some(mut control) = self.control {
            control.used = 0;
            control.recorded_end = Some(end);
            voice.research.sequence_control = Some(control);
        }
    }
}
