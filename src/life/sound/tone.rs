use crate::core::meter::MeterAdvance;
#[cfg(feature = "research")]
#[path = "tone/body_probe.rs"]
mod body_probe;

use super::envelope::Envelope;
use crate::core::meter::MeterState;
use crate::core::timebase::{Tick, Timebase};
use crate::life::phonation_engine::ToneUpdate;
use crate::life::sound::any_backend::{AnyBackend, DriveMode};
use crate::life::sound::control::{ControlRamp, ToneControlBlock};
use crate::life::sound::{BodyKind, BodySnapshot, RenderModulator, RenderModulatorSpec};
use crate::life::voice::ArticulationSignal;
use std::collections::VecDeque;

const SINE_IMPULSE_BOOST_GAIN: f32 = 0.2;
const SINE_IMPULSE_BOOST_MAX: f32 = 1.0;
const SINE_IMPULSE_BOOST_DECAY_SEC: f32 = 0.08;

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(test, derive(serde::Serialize, serde::Deserialize))]
pub struct ToneAdsr {
    pub attack_sec: f32,
    pub decay_sec: f32,
    pub sustain_level: f32,
    pub release_sec: f32,
}

#[derive(Debug, Clone, Copy)]
struct PendingUpdate {
    at_tick: Tick,
    update: ToneUpdate,
}

#[derive(Debug, Clone, Copy)]
struct PendingTrigger {
    at_tick: Tick,
    energy: f32,
}

#[cfg(feature = "research")]
#[path = "tone/prototype/active.rs"]
mod prototype;
#[cfg(not(feature = "research"))]
#[path = "tone/prototype/inactive.rs"]
mod prototype;

use prototype::PrototypeTone;

#[derive(Clone)]
pub struct Tone {
    pub(crate) phrase_state: PhraseRenderState,
    prototype: PrototypeTone,
    backend: AnyBackend,
    render_modulator: Option<RenderModulator>,
    pending_impulse_energy: f32,
    envelope: Envelope,
    pending_updates: VecDeque<PendingUpdate>,
    pending_trigger: Option<PendingTrigger>,
    current_amp: f32,
    target_amp: f32,
    current_pitch_hz: f32,
    target_pitch_hz: f32,
    amp_tau_sec: f32,
    pitch_tau_sec: f32,
    amp_alpha: f32,
    pitch_alpha: f32,
    sample_dt: f32,
    continuous_drive: f32,
    noise_state: u64,
    started: bool,
    sine_impulse_boost: f32,
    #[cfg(test)]
    radiated_amplitude: f32,
}

#[cfg(feature = "research")]
#[derive(Clone)]
pub(crate) struct PhraseRenderState {
    pub(crate) phrase: Option<crate::life::phrase_boundary::PhraseTone>,
    pub(crate) phrase_on: bool,
    pub(crate) phrase_off: bool,
    pub(crate) phrase_pitch_changed: bool,
    pub(crate) phrase_off_origin: &'static str,
    pub(crate) phrase_gain: f32,
}

#[cfg(feature = "research")]
impl Default for PhraseRenderState {
    fn default() -> Self {
        Self {
            phrase: None,
            phrase_on: false,
            phrase_off: false,
            phrase_pitch_changed: false,
            phrase_off_origin: "materialized_duration",
            phrase_gain: 1.,
        }
    }
}

#[cfg(not(feature = "research"))]
#[derive(Clone, Default)]
pub(crate) struct PhraseRenderState;

#[cfg(feature = "research")]
impl PhraseRenderState {
    fn keeps_active(&self) -> bool {
        self.phrase_on && !self.phrase_off
    }

    fn release(&mut self, in_hold: bool, origin: &'static str) -> bool {
        if self.phrase.is_some() {
            if self.phrase_off {
                return false;
            }
            if in_hold {
                self.phrase_off_origin = origin;
            }
        }
        true
    }

    fn pitch_update(&mut self, update: &ToneUpdate) {
        if self.phrase.is_some() && !self.phrase_off && update.target_freq_hz.is_some() {
            self.phrase_pitch_changed = true;
        }
    }

    fn supports_self_model(&self) -> bool {
        self.phrase.is_none_or(|p| p.reservation.is_none())
    }

    fn forecast_gain(&self) -> f32 {
        self.phrase_gain
    }

    fn scale_burst(&self, rms: &mut f32) {
        *rms *= self.phrase_gain;
    }

    #[inline]
    fn apply_gain(&self, sample: f32) -> f32 {
        if self.phrase_gain != 1. {
            sample * self.phrase_gain
        } else {
            sample
        }
    }
}

#[cfg(not(feature = "research"))]
impl PhraseRenderState {
    #[inline(always)]
    fn keeps_active(&self) -> bool {
        false
    }

    #[inline(always)]
    fn release(&mut self, _: bool, _: &'static str) -> bool {
        true
    }

    #[inline(always)]
    fn pitch_update(&mut self, _: &ToneUpdate) {}

    #[cfg(test)]
    #[inline(always)]
    fn supports_self_model(&self) -> bool {
        true
    }

    #[cfg(test)]
    #[inline(always)]
    fn forecast_gain(&self) -> f32 {
        1.
    }

    #[cfg(test)]
    #[inline(always)]
    fn scale_burst(&self, _: &mut f32) {}

    #[inline(always)]
    fn apply_gain(&self, sample: f32) -> f32 {
        sample
    }
}

impl std::fmt::Debug for Tone {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tone")
            .field("envelope", &self.envelope)
            .finish_non_exhaustive()
    }
}

impl Tone {
    #[cfg(test)]
    pub(crate) fn set_render_cost_oracle(&mut self, enabled: bool) {
        match &mut self.backend {
            AnyBackend::Oscillator(bank) => bank.set_render_cost_oracle(enabled),
            AnyBackend::Resonator(engine) => engine.set_render_cost_oracle(enabled),
        }
    }

    #[cfg(test)]
    pub(crate) fn assert_render_state_bits(&self, other: &Self) {
        let floats = |t: &Self| {
            [
                t.pending_impulse_energy,
                t.current_amp,
                t.target_amp,
                t.current_pitch_hz,
                t.target_pitch_hz,
                t.amp_tau_sec,
                t.pitch_tau_sec,
                t.amp_alpha,
                t.pitch_alpha,
                t.sample_dt,
                t.continuous_drive,
                t.sine_impulse_boost,
                t.radiated_amplitude,
                t.envelope.sustain_level,
                t.envelope.decay_lambda,
            ]
            .map(f32::to_bits)
        };
        assert_eq!(floats(self), floats(other));
        assert_eq!(self.envelope, other.envelope);
        assert_eq!(self.started, other.started);
        assert_eq!(self.noise_state, other.noise_state);
        assert_eq!(self.prototype, other.prototype);
        assert_eq!(
            format!("{:?}", self.pending_updates),
            format!("{:?}", other.pending_updates)
        );
        assert_eq!(
            format!("{:?}", self.pending_trigger),
            format!("{:?}", other.pending_trigger)
        );
        assert_eq!(
            format!("{:?}", self.render_modulator),
            format!("{:?}", other.render_modulator)
        );
        match (&self.backend, &other.backend) {
            (AnyBackend::Oscillator(a), AnyBackend::Oscillator(b)) => a.assert_render_state_bits(b),
            (AnyBackend::Resonator(a), AnyBackend::Resonator(b)) => a.assert_render_state_bits(b),
            _ => panic!("backend changed"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        time: Timebase,
        onset: Tick,
        duration: Tick,
        freq_hz: f32,
        amp: f32,
        body: Option<BodySnapshot>,
        render_modulator: Option<RenderModulatorSpec>,
        adsr: Option<ToneAdsr>,
    ) -> Option<Self> {
        Self::from_snapshot_ref(
            time,
            onset,
            duration,
            freq_hz,
            amp,
            body.as_ref(),
            render_modulator,
            adsr,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_snapshot_ref(
        time: Timebase,
        onset: Tick,
        duration: Tick,
        freq_hz: f32,
        amp: f32,
        body: Option<&BodySnapshot>,
        render_modulator: Option<RenderModulatorSpec>,
        adsr: Option<ToneAdsr>,
    ) -> Option<Self> {
        if duration == 0 || freq_hz <= 0.0 {
            return None;
        }
        if !freq_hz.is_finite() || !amp.is_finite() {
            return None;
        }
        if amp == 0.0 {
            return None;
        }

        let default_snapshot;
        let snapshot = match body {
            Some(snapshot) => snapshot,
            None => {
                default_snapshot = default_body_snapshot();
                &default_snapshot
            }
        };
        let amp_scale = snapshot.amp_scale;
        let amp = amp * amp_scale.clamp(0.0, 1.0);
        if !amp.is_finite() || amp <= 0.0 {
            return None;
        }

        let backend = AnyBackend::from_snapshot(time.fs, snapshot).ok()?;

        let envelope = preview_envelope(time, onset, duration, adsr);

        let sample_dt = if time.fs.is_finite() && time.fs > 0.0 {
            1.0 / time.fs
        } else {
            0.0
        };
        let current_amp = amp.max(0.0);
        let target_amp = current_amp;
        let current_pitch_hz = freq_hz;
        let target_pitch_hz = current_pitch_hz;
        let amp_tau_sec = 0.0;
        let pitch_tau_sec = 0.0;
        let amp_alpha = smoothing_alpha(sample_dt, amp_tau_sec);
        let pitch_alpha = smoothing_alpha(sample_dt, pitch_tau_sec);

        Some(Self {
            phrase_state: Default::default(),

            prototype: Default::default(),
            backend,
            render_modulator: render_modulator.map(RenderModulator::from_spec),
            pending_impulse_energy: 0.0,
            envelope,
            // Pre-sized so the common worker_loop insert path does not reallocate.
            // Deeper queues still grow; the capacity is a budget, not a bound.
            pending_updates: VecDeque::with_capacity(16),
            pending_trigger: None,
            current_amp,
            target_amp,
            current_pitch_hz,
            target_pitch_hz,
            amp_tau_sec,
            pitch_tau_sec,
            amp_alpha,
            pitch_alpha,
            sample_dt,
            continuous_drive: 0.0,
            noise_state: 0x9E3779B97F4A7C15_u64.wrapping_add(onset),
            started: false,
            sine_impulse_boost: 0.0,
            #[cfg(test)]
            radiated_amplitude: 0.0,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn reset_for_reuse(
        &mut self,
        time: Timebase,
        onset: Tick,
        duration: Tick,
        freq_hz: f32,
        amp: f32,
        snapshot: &BodySnapshot,
        render_modulator: Option<RenderModulatorSpec>,
        adsr: Option<ToneAdsr>,
    ) -> bool {
        if duration == 0 || freq_hz <= 0.0 || !freq_hz.is_finite() || !amp.is_finite() || amp == 0.0
        {
            return false;
        }
        let amp = amp * snapshot.amp_scale.clamp(0.0, 1.0);
        if !amp.is_finite() || amp <= 0.0 {
            return false;
        }
        let sample_dt = if time.fs.is_finite() && time.fs > 0.0 {
            1.0 / time.fs
        } else {
            0.0
        };
        let current_amp = amp.max(0.0);
        self.phrase_state = Default::default();
        self.prototype = Default::default();
        self.backend.reset_state(snapshot);
        self.render_modulator = render_modulator.map(RenderModulator::from_spec);
        self.pending_impulse_energy = 0.0;
        self.envelope = preview_envelope(time, onset, duration, adsr);
        self.pending_updates.clear();
        self.pending_trigger = None;
        self.current_amp = current_amp;
        self.target_amp = current_amp;
        self.current_pitch_hz = freq_hz;
        self.target_pitch_hz = freq_hz;
        self.amp_tau_sec = 0.0;
        self.pitch_tau_sec = 0.0;
        self.amp_alpha = smoothing_alpha(sample_dt, 0.0);
        self.pitch_alpha = smoothing_alpha(sample_dt, 0.0);
        self.sample_dt = sample_dt;
        self.continuous_drive = 0.0;
        self.noise_state = 0x9E3779B97F4A7C15_u64.wrapping_add(onset);
        self.started = false;
        self.sine_impulse_boost = 0.0;
        #[cfg(test)]
        {
            self.radiated_amplitude = 0.0;
        }
        true
    }

    pub(crate) fn update_motion(
        &mut self,
        clock: Option<super::pitch_motion::MotionClock>,
        amount: f32,
    ) {
        if let AnyBackend::Oscillator(bank) = &mut self.backend {
            bank.update_motion(clock, amount);
        }
    }

    pub(crate) fn set_motion_clock(&mut self, clock: super::pitch_motion::MotionClock) {
        if let AnyBackend::Oscillator(bank) = &mut self.backend {
            bank.set_motion_clock(clock);
        }
    }

    pub fn seed_modal_phases(&mut self, seed: u64) {
        self.backend.seed_modal_phases(seed);
        if self.prototype.enabled() {
            self.noise_state = seed;
        }
    }

    #[cfg(any(test, feature = "research"))]
    pub(crate) fn supports_self_model(&self) -> bool {
        if self.prototype.enabled() {
            return false;
        }
        self.phrase_state.supports_self_model()
    }

    pub fn note_off(&mut self, tick: Tick) {
        if !self
            .phrase_state
            .release(tick <= self.envelope.hold_end, "command_off")
        {
            return;
        }
        self.envelope = self.envelope.with_release(tick);
    }

    pub(crate) fn release_for_replacement(&mut self, tick: Tick) {
        if !self
            .phrase_state
            .release(tick <= self.envelope.hold_end, "replacement_off")
        {
            return;
        }
        self.envelope = self.envelope.with_replacement_release(tick);
    }

    pub fn note_on(&mut self, tick: Tick) {
        if tick > self.envelope.onset {
            self.envelope.onset = tick;
            if self.envelope.hold_end < self.envelope.onset {
                self.envelope.hold_end = self.envelope.onset;
                self.envelope.release_end = self
                    .envelope
                    .hold_end
                    .saturating_add(self.envelope.release_ticks);
            }
        }
    }

    pub fn arm_onset_trigger(&mut self, energy: f32) {
        if !energy.is_finite() || energy <= 0.0 {
            return;
        }
        self.pending_trigger = Some(PendingTrigger {
            at_tick: self.envelope.onset,
            energy,
        });
    }

    pub fn trigger_impulse(&mut self, energy: f32) {
        if self.prototype.blocked() {
            return;
        }
        if !energy.is_finite() || energy <= 0.0 {
            return;
        }
        self.pending_impulse_energy += energy;
    }

    pub fn schedule_update(&mut self, at_tick: Tick, update: ToneUpdate) -> bool {
        if self
            .prototype
            .rejects_update(at_tick, self.envelope.release_end, &update)
        {
            return false;
        }
        if update.is_empty() {
            return true;
        }
        let insert_at = self
            .pending_updates
            .iter()
            .position(|pending| pending.at_tick > at_tick)
            .unwrap_or(self.pending_updates.len());
        self.pending_updates
            .insert(insert_at, PendingUpdate { at_tick, update });
        true
    }

    pub fn apply_updates_if_due(&mut self, tick: Tick) {
        if self.prototype.enabled() && tick >= self.envelope.release_end {
            self.pending_updates.clear();
            return;
        }
        while let Some(pending) = self.pending_updates.pop_front() {
            if pending.at_tick > tick {
                self.pending_updates.push_front(pending);
                break;
            }
            self.apply_update(&pending.update);
        }
        if tick >= self.envelope.hold_end {
            if self.prototype.enabled() {
                return;
            }
            self.pending_updates.clear();
        }
    }

    #[cfg(test)]
    pub(crate) fn harmonic_execution_state(&self) -> (bool, f32) {
        (self.started, self.target_pitch_hz)
    }

    #[cfg(any(test, feature = "research"))]
    fn forecast_gain(&self) -> f32 {
        self.phrase_state.forecast_gain()
    }

    #[cfg(any(test, feature = "research"))]
    pub(crate) fn phrase_release(&self) -> Tick {
        self.envelope.hold_end
    }

    pub fn render_tick(&mut self, tick: Tick, _fs: f32, dt: f32, rhythms: &MeterState) -> f32 {
        if let AnyBackend::Oscillator(bank) = &mut self.backend {
            bank.at_tick(tick);
        }
        let sample = self.render_unscaled_tick(tick, dt, rhythms);
        self.phrase_state.apply_gain(sample)
    }

    fn articulation_signal(&mut self, rhythms: &MeterState, dt: f32) -> ArticulationSignal {
        if let Some(modulator) = &mut self.render_modulator {
            return modulator.process(rhythms, dt);
        }
        // Author rule: retain the weak fallback gain for unmodulated tones.
        let gain = 1.0 + 0.05 * rhythms.subdivision_prediction_error().clamp(0.0, 1.0);
        ArticulationSignal {
            amplitude: gain,
            strike_gain: gain,
            is_active: true,
            relaxation: rhythms.subdivision.confidence,
            tension: rhythms.subdivision_prediction_error(),
        }
    }

    fn render_unscaled_tick(&mut self, tick: Tick, dt: f32, rhythms: &MeterState) -> f32 {
        #[cfg(test)]
        {
            self.radiated_amplitude = 0.0;
        }
        if let Some(sample) = self.render_prototype_sample(tick, dt, rhythms) {
            return sample;
        }
        if let Some(trigger) = self.pending_trigger
            && tick >= trigger.at_tick
        {
            self.pending_trigger = None;
            self.trigger_impulse(trigger.energy);
        }
        self.advance_smoothing();
        let gain = self.gain_at(tick);

        let mut signal = self.articulation_signal(rhythms, dt);
        signal.amplitude *= gain;
        signal.is_active = signal.is_active && signal.amplitude > 0.0;

        let impulse = self.pending_impulse_energy;
        self.pending_impulse_energy = 0.0;
        if impulse > 0.0 {
            self.started = true;
            if self.backend.is_sine() {
                self.sine_impulse_boost = (self.sine_impulse_boost
                    + impulse * SINE_IMPULSE_BOOST_GAIN)
                    .clamp(0.0, SINE_IMPULSE_BOOST_MAX);
            }
        }
        if !self.started {
            return 0.0;
        }

        let drive = match self.backend.drive_mode() {
            DriveMode::None => 0.0,
            DriveMode::Deterministic => impulse + self.continuous_drive * signal.amplitude,
            DriveMode::Noisy => {
                let noise = fast_noise(&mut self.noise_state);
                impulse + self.continuous_drive * signal.amplitude * noise
            }
        };
        let ctrl = ToneControlBlock {
            pitch_hz: ControlRamp {
                start: self.current_pitch_hz.max(1.0),
                step: 0.0,
            },
            amp: ControlRamp {
                start: self.current_amp.max(0.0),
                step: 0.0,
            },
        };
        let mut out = [0.0f32; 1];
        self.backend
            .render_block(std::slice::from_ref(&drive), ctrl, &mut out);
        let noise = if let AnyBackend::Oscillator(bank) = &mut self.backend {
            let strike = if (self.envelope.onset..self.envelope.release_end).contains(&tick) {
                impulse
            } else {
                0.
            };
            bank.attack_sample(
                self.current_pitch_hz,
                tick,
                strike,
                self.current_amp * signal.strike_gain,
            )
        } else {
            0.
        };
        if !signal.is_active {
            return noise;
        }
        #[cfg(test)]
        if let AnyBackend::Oscillator(bank) = &self.backend {
            self.radiated_amplitude = self.current_amp.max(0.0)
                * signal.amplitude
                * if bank.is_sine() {
                    1.0 + self.sine_impulse_boost
                } else {
                    bank.excitation_gain_for_test()
                };
        }
        let mut sample = out[0] * signal.amplitude;
        if self.backend.is_sine() {
            sample *= 1.0 + self.sine_impulse_boost;
            self.sine_impulse_boost *= impulse_boost_decay(self.sample_dt);
        }
        if noise != 0. {
            sample += noise;
        }
        sample
    }

    pub(crate) fn render_steady_slice(
        &mut self,
        start_tick: Tick,
        dt: f32,
        rhythms: &[MeterState],
        out: &mut [f32],
    ) -> bool {
        use super::oscillator_bank::PITCH_REFRESH_PERIOD_SAMPLES;
        if out.len() <= 1 || rhythms.len() < out.len() {
            return false;
        }
        let Some(last_tick) = start_tick.checked_add((out.len() - 1) as Tick) else {
            return false;
        };
        if self.prototype.enabled()
            || !self.started
            || self.pending_trigger.is_some()
            || self.pending_impulse_energy != 0.0
            || !self.pending_updates.is_empty()
            || !self.current_pitch_hz.is_finite()
            || self.current_pitch_hz < 1.0
            || self.next_pitch_hz().to_bits() != self.current_pitch_hz.to_bits()
        {
            return false;
        }
        let is_sine = match &self.backend {
            AnyBackend::Oscillator(bank) if bank.attack_idle() => bank.is_sine(),
            _ => return false,
        };
        let drive_mode = self.backend.drive_mode();
        if !matches!(drive_mode, DriveMode::None | DriveMode::Deterministic) {
            return false;
        }

        let pitch = self.current_pitch_hz.max(1.0);
        let mut carrier = [0.0f32; PITCH_REFRESH_PERIOD_SAMPLES];
        let mut amp_buf = [0.0f32; PITCH_REFRESH_PERIOD_SAMPLES];
        let mut sig_amp = [0.0f32; PITCH_REFRESH_PERIOD_SAMPLES];
        let mut drive_buf = [0.0f32; PITCH_REFRESH_PERIOD_SAMPLES];
        let mut active_buf = [false; PITCH_REFRESH_PERIOD_SAMPLES];

        let mut pos = 0;
        while pos < out.len() {
            let tick0 = start_tick + pos as Tick;
            self.advance_amp_smoothing();
            let amp0 = self.current_amp.max(0.0);
            let gain0 = self.gain_at(tick0);
            let mut signal0 = self.articulation_signal(&rhythms[pos], dt);
            signal0.amplitude *= gain0;
            let active0 = signal0.is_active && signal0.amplitude > 0.0;
            let drive0 = match drive_mode {
                DriveMode::None => 0.0,
                DriveMode::Deterministic => self.continuous_drive * signal0.amplitude,
                DriveMode::Noisy => unreachable!("excluded by drive_mode guard"),
            };
            amp_buf[0] = amp0;
            sig_amp[0] = signal0.amplitude;
            drive_buf[0] = drive0;
            active_buf[0] = active0;

            let (p, n, len) = match &mut self.backend {
                AnyBackend::Oscillator(bank) => {
                    bank.begin_constant_pitch_segment(pitch, drive0, tick0, out.len() - pos)
                }
                _ => unreachable!("excluded by backend guard"),
            };

            for k in 1..len {
                let idx = pos + k;
                let tick = start_tick + idx as Tick;
                self.advance_amp_smoothing();
                let amp = self.current_amp.max(0.0);
                let gain = self.gain_at(tick);
                let mut signal = self.articulation_signal(&rhythms[idx], dt);
                signal.amplitude *= gain;
                let active = signal.is_active && signal.amplitude > 0.0;
                let drive = match drive_mode {
                    DriveMode::None => 0.0,
                    DriveMode::Deterministic => self.continuous_drive * signal.amplitude,
                    DriveMode::Noisy => unreachable!("excluded by drive_mode guard"),
                };
                amp_buf[k] = amp;
                sig_amp[k] = signal.amplitude;
                drive_buf[k] = drive;
                active_buf[k] = active;
            }

            let AnyBackend::Oscillator(bank) = &mut self.backend else {
                unreachable!("excluded by backend guard");
            };
            for &d in &drive_buf[1..len] {
                bank.advance_spectral_env_sample(d);
            }
            carrier[..len].fill(0.0);
            bank.render_segment_unit_carrier(&mut carrier[..len]);

            for k in 0..len {
                let amp = amp_buf[k];
                let mut raw = 0.0f32;
                if amp.is_finite() {
                    let drive_gain = bank.excitation_gain(drive_buf[k]);
                    raw += amp.max(0.0) * drive_gain * carrier[k];
                }
                if !active_buf[k] {
                    #[cfg(test)]
                    {
                        self.radiated_amplitude = 0.0;
                    }
                    out[pos + k] = self.phrase_state.apply_gain(0.0);
                    continue;
                }
                #[cfg(test)]
                {
                    self.radiated_amplitude = amp.max(0.0)
                        * sig_amp[k]
                        * if is_sine {
                            1.0 + self.sine_impulse_boost
                        } else {
                            bank.excitation_gain_for_test()
                        };
                }
                let mut sample = raw * sig_amp[k];
                if is_sine {
                    sample *= 1.0 + self.sine_impulse_boost;
                    self.sine_impulse_boost *= impulse_boost_decay(self.sample_dt);
                }
                out[pos + k] = self.phrase_state.apply_gain(sample);
            }

            bank.finish_constant_pitch_segment(p, n, len);
            pos += len;
        }

        if let AnyBackend::Oscillator(bank) = &mut self.backend {
            bank.at_tick(last_tick.saturating_add(1));
            #[cfg(debug_assertions)]
            bank.debug_assert_state_norms_sane();
        }
        true
    }

    pub fn render_block(
        &mut self,
        start_tick: Tick,
        fs: f32,
        dt: f32,
        rhythms: &mut MeterState,
        out: &mut [f32],
    ) {
        let end = start_tick.saturating_add(out.len() as Tick);
        let mut tick = start_tick;
        for sample in out.iter_mut() {
            *sample = self.render_tick(tick, fs, dt, rhythms);
            rhythms.advance_in_place(dt);
            tick = tick.saturating_add(1);
            if tick >= end {
                break;
            }
        }
    }

    pub fn set_continuous_drive(&mut self, level: f32) {
        self.continuous_drive = if self.backend.supports_continuous_drive() {
            if level.is_finite() {
                level.max(0.0)
            } else {
                0.0
            }
        } else {
            0.0
        };
    }

    pub fn set_smoothing_tau_sec(&mut self, tau_sec: f32) {
        let tau = if tau_sec.is_finite() {
            tau_sec.max(0.0)
        } else {
            0.0
        };
        self.amp_tau_sec = tau;
        self.pitch_tau_sec = tau;
        self.amp_alpha = smoothing_alpha(self.sample_dt, self.amp_tau_sec);
        self.pitch_alpha = smoothing_alpha(self.sample_dt, self.pitch_tau_sec);
        if self.amp_alpha >= 1.0 {
            self.current_amp = self.target_amp;
        }
        if self.pitch_alpha >= 1.0 {
            self.current_pitch_hz = self.target_pitch_hz;
        }
    }

    #[cfg(test)]
    pub(crate) fn debug_target_amp(&self) -> f32 {
        self.target_amp
    }

    #[cfg(test)]
    pub(crate) fn debug_current_amp(&self) -> f32 {
        self.current_amp
    }

    #[cfg(test)]
    pub(crate) fn debug_target_freq_hz(&self) -> f32 {
        self.target_pitch_hz
    }

    #[cfg(test)]
    pub(crate) fn debug_current_freq_hz(&self) -> f32 {
        self.current_pitch_hz
    }

    #[cfg(any(test, feature = "research"))]
    pub(crate) fn prediction_sine(&self, now: Tick) -> Option<super::sine_forecast::SineForecast> {
        if !self.supports_self_model() {
            return None;
        }
        // Log-domain smoothing can settle one rounding step away from its target.
        if (self.current_pitch_hz != self.target_pitch_hz
            && self.next_pitch_hz() != self.current_pitch_hz)
            || self
                .pending_updates
                .iter()
                .take(5)
                .any(|u| u.update.target_freq_hz.is_some() || u.update.continuous_drive.is_some())
            || (self.started && self.pending_trigger.is_some())
            || (self.pending_impulse_energy > 0. && self.pending_trigger.is_some())
        {
            return None;
        }
        let AnyBackend::Oscillator(backend) = &self.backend else {
            return None;
        };
        let (state, rotation) = backend.sine_state(if self.started {
            self.current_pitch_hz
        } else {
            self.settled_pitch_hz()
        })?;
        let first_sample = if self.started || self.pending_impulse_energy > 0. {
            now
        } else {
            self.pending_trigger?.at_tick.max(now)
        };
        if first_sample < self.envelope.onset {
            return None;
        }
        let impulse = if self.pending_impulse_energy > 0. {
            self.pending_impulse_energy
        } else {
            self.pending_trigger.map_or(0., |t| t.energy)
        };
        Some(super::sine_forecast::SineForecast {
            first_sample,
            state,
            rotation,
            boost: (self.sine_impulse_boost + impulse * SINE_IMPULSE_BOOST_GAIN)
                .clamp(0., SINE_IMPULSE_BOOST_MAX),
            boost_decay: impulse_boost_decay(self.sample_dt),
        })
    }

    /// Carrier lanes of the harmonic and modal backends under the same static-tone
    /// conditions as `prediction_sine`. Continuous drive is not forecast.
    #[cfg(any(test, feature = "research"))]
    pub(crate) fn prediction_bank(
        &self,
        now: Tick,
        rhythms: &MeterState,
    ) -> Option<super::bank_forecast::BankForecast> {
        if !self.supports_self_model() {
            return None;
        }
        if (self.current_pitch_hz != self.target_pitch_hz
            && self.next_pitch_hz() != self.current_pitch_hz)
            || self.continuous_drive != 0.
            || self
                .pending_updates
                .iter()
                .take(5)
                .any(|u| u.update.target_freq_hz.is_some() || u.update.continuous_drive.is_some())
            || (self.started && self.pending_trigger.is_some())
            || (self.pending_impulse_energy > 0. && self.pending_trigger.is_some())
        {
            return None;
        }
        let (first_sample, impulse) = if self.started {
            // A direct impulse would re-excite the ringing bank on the next sample.
            if self.pending_impulse_energy > 0. {
                return None;
            }
            (now, None)
        } else if self.pending_impulse_energy > 0. {
            (now, Some(self.pending_impulse_energy))
        } else {
            let trigger = self.pending_trigger?;
            (trigger.at_tick.max(now), Some(trigger.energy))
        };
        if first_sample < self.envelope.onset {
            return None;
        }
        let pitch = if self.started {
            self.current_pitch_hz
        } else {
            self.settled_pitch_hz()
        }
        .max(1.);
        match &self.backend {
            AnyBackend::Oscillator(bank) => {
                let mut forecast = bank.bank_forecast(pitch, first_sample, impulse)?;
                if let Some(burst) = &mut forecast.burst {
                    if impulse.is_some() {
                        // Forecast the same excitation gain that the renderer latches at a strike.
                        let control = self.prediction_control(now, rhythms);
                        let amp = control
                            .amplitude_at(first_sample, self.current_amp * self.forecast_gain())?;
                        let gain = control.gain_at(first_sample)?;
                        burst.rms *= (amp * gain) as f32;
                    } else {
                        self.phrase_state.scale_burst(&mut burst.rms);
                    }
                }
                Some(forecast)
            }
            AnyBackend::Resonator(engine) => engine.bank_forecast(pitch, first_sample, impulse),
        }
    }

    #[cfg(any(test, feature = "research"))]
    pub(crate) fn prediction_control(
        &self,
        now: Tick,
        rhythms: &MeterState,
    ) -> super::control_forecast::ControlForecast {
        assert!(
            self.supports_self_model(),
            "phase3 self model unsupported: renderer"
        );
        use super::control_forecast::{
            AmplitudeModel, AmplitudeSmoothing, AmplitudeUpdate, AmplitudeUpdates, ControlForecast,
        };
        let mut updates = AmplitudeUpdates::default();
        let mut valid_until = None;
        for (scanned, pending) in self.pending_updates.iter().enumerate() {
            if scanned == updates.events.len()
                || pending.update.target_freq_hz.is_some()
                || pending.update.continuous_drive.is_some()
            {
                valid_until = Some(pending.at_tick.max(now));
                break;
            }
            if let Some(target) = pending.update.target_amp.filter(|a| a.is_finite()) {
                updates.events[updates.len] = AmplitudeUpdate {
                    at_sample: pending.at_tick.max(now),
                    target: target.max(0.) * self.forecast_gain(),
                };
                updates.len += 1;
            }
        }
        ControlForecast {
            issued_at: now,
            valid_until,
            amplitude_smoothing: (self.current_amp != self.target_amp || updates.len > 0)
                .then_some(AmplitudeSmoothing {
                    current: self.current_amp * self.forecast_gain(),
                    target: self.target_amp * self.forecast_gain(),
                    alpha: self.amp_alpha,
                }),
            amplitude_updates: (updates.len > 0).then_some(updates),
            sample_dt: self.sample_dt,
            starts_at: if self.started || self.pending_impulse_energy > 0. {
                Some(now)
            } else {
                self.pending_trigger.map(|t| t.at_tick.max(now))
            },
            model: self.render_modulator.as_ref().map_or(
                AmplitudeModel::Unmodulated {
                    gain: 1. + 0.05 * rhythms.subdivision_prediction_error().clamp(0., 1.),
                },
                |m| m.amplitude_model(rhythms),
            ),
        }
    }

    #[cfg(any(test, feature = "research"))]
    pub(crate) fn prediction_parameters(&self, release: Option<Tick>) -> (f32, f32, Envelope) {
        assert!(
            self.supports_self_model(),
            "phase3 self model unsupported: renderer"
        );
        let envelope = release.map_or(self.envelope, |at| self.envelope.with_release(at));
        (
            self.current_pitch_hz,
            self.current_amp * self.forecast_gain(),
            envelope,
        )
    }

    pub(crate) fn sound_end_tick(&self) -> Tick {
        let release = self.envelope.release_end;
        let AnyBackend::Oscillator(bank) = &self.backend else {
            return release;
        };
        let pending = self.pending_trigger.filter(|t| t.at_tick < release);
        let release = release.max(bank.last_burst_end());
        let burst = pending
            .and_then(|trigger| bank.burst(self.current_pitch_hz, trigger.at_tick, trigger.energy));
        burst.map_or(release, |b| release.max(b.end()))
    }

    pub fn end_tick(&self) -> Tick {
        if self.prototype.enabled() {
            return Tick::MAX;
        }
        self.sound_end_tick()
    }

    pub fn onset(&self) -> Tick {
        self.envelope.onset
    }

    #[inline]
    pub(crate) fn active_at(&self, now: Tick) -> bool {
        !self.is_done(now) || self.phrase_state.keeps_active()
    }

    pub fn is_done(&self, now: Tick) -> bool {
        if let Some(done) = self.prototype.retired() {
            return done;
        }
        now >= self.end_tick()
    }

    fn apply_update(&mut self, update: &ToneUpdate) {
        self.phrase_state.pitch_update(update);
        if let Some(freq_hz) = update.target_freq_hz
            && freq_hz.is_finite()
            && freq_hz > 0.0
        {
            self.target_pitch_hz = freq_hz;
            if self.pitch_alpha >= 1.0 {
                self.current_pitch_hz = freq_hz;
            }
        }
        if let Some(amp) = update.target_amp
            && amp.is_finite()
        {
            let amp = amp.max(0.0);
            self.target_amp = amp;
            if self.amp_alpha >= 1.0 {
                self.current_amp = amp;
            }
        }
        if let Some(drive) = update.continuous_drive {
            self.set_continuous_drive(drive);
        }
    }

    /// The pitch the next smoothing step would render.
    fn next_pitch_hz(&self) -> f32 {
        self.pitch_step_from(self.current_pitch_hz)
    }

    fn pitch_step_from(&self, current: f32) -> f32 {
        let next = if self.pitch_alpha >= 1.0 || current <= 0.0 || self.target_pitch_hz <= 0.0 {
            self.target_pitch_hz
        } else {
            smooth_step(current.ln(), self.target_pitch_hz.ln(), self.pitch_alpha).exp()
        };
        if next.is_finite() && next > 0.0 {
            next
        } else {
            self.target_pitch_hz
        }
    }

    /// The pitch an unstarted tone renders: log-domain smoothing rounds a static pitch onto
    /// its own fixed point within a few samples, and a carrier forecast must turn at it.
    #[cfg(any(test, feature = "research"))]
    fn settled_pitch_hz(&self) -> f32 {
        let mut pitch = self.current_pitch_hz;
        for _ in 0..8 {
            let next = self.pitch_step_from(pitch);
            if next == pitch {
                break;
            }
            pitch = next;
        }
        pitch
    }

    fn advance_amp_smoothing(&mut self) {
        self.current_amp = smooth_step(self.current_amp, self.target_amp, self.amp_alpha);
        if !self.current_amp.is_finite() {
            self.current_amp = self.target_amp;
        }
        self.current_amp = self.current_amp.max(0.0);
    }

    fn advance_smoothing(&mut self) {
        self.advance_amp_smoothing();

        // Smooth pitch in log2 space so equal semitone steps take equal time.
        self.current_pitch_hz = self.next_pitch_hz();
    }

    fn gain_at(&self, tick: Tick) -> f32 {
        self.envelope.gain_at(tick)
    }
}

#[cfg(feature = "research")]
impl Tone {
    /// Reuse a recipe-only tone; no PCM, phase draw, or backend allocation occurs here.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn preview_new_energy(
        &mut self,
        time: Timebase,
        onset: Tick,
        hold: Tick,
        amp: f32,
        amp_scale: f32,
        adsr: Option<ToneAdsr>,
        modulator: RenderModulatorSpec,
        rhythms: &MeterState,
        renderer_phase3: bool,
    ) -> Option<crate::life::tone_energy::ToneEnergy> {
        if renderer_phase3 {
            return None;
        }
        if !self.supports_self_model() || hold == 0 {
            return None;
        }
        self.envelope = preview_envelope(time, onset, hold, adsr);
        self.current_amp = amp * amp_scale.clamp(0., 1.);
        self.target_amp = self.current_amp;
        self.render_modulator = Some(RenderModulator::from_spec(modulator));
        self.note_on(onset);
        self.arm_onset_trigger(1.);
        let (_, amplitude, envelope) = self.prediction_parameters(None);
        Some(crate::life::tone_energy::ToneEnergy {
            amplitude,
            envelope,
            control: Some(self.prediction_control(onset, rhythms)),
            scheduled_release: None,
            sine: None,
            bank: None,
        })
    }

    pub(crate) fn next_phrase_event(&self, at: Tick, end: Tick) -> Tick {
        if self.phrase_state.phrase.is_none() {
            return end;
        }
        let mut next = end;
        if let Some(update) = self.pending_updates.front() {
            next = next.min(update.at_tick);
            let clear_at = if self.prototype.enabled() {
                self.envelope.release_end
            } else {
                self.envelope.hold_end
            };
            if clear_at > at {
                next = next.min(clear_at);
            }
        }
        if self.phrase_state.phrase_on && !self.phrase_state.phrase_off {
            next = next.min(self.phrase_release());
        } else if !self.phrase_state.phrase_on && self.onset() > at {
            next = next.min(self.onset());
        }
        next.max(at.saturating_add(1)).min(end)
    }

    pub(crate) fn phrase_receipt_bound(&self) -> usize {
        // On, Off, late and overlap markers plus validity changes from queued updates.
        self.phrase_state
            .phrase
            .map_or(0, |_| 4 + self.pending_updates.capacity())
    }

    pub(crate) fn phrase_start_due(&self, at: Tick) -> bool {
        if self.prototype.blocked() {
            return false;
        }
        at >= self.envelope.onset
            && at < self.envelope.release_end
            && !self.started
            && (self.pending_impulse_energy > 0.
                || self.pending_trigger.is_some_and(|t| at >= t.at_tick))
    }

    pub(crate) fn phrase_pitch(&self) -> Option<f32> {
        self.backend.is_sine().then_some(self.current_pitch_hz)
    }

    pub(crate) fn harmonic_relation_state(&self, sample: Tick) -> (bool, f32, f32, bool) {
        (
            self.started,
            self.current_pitch_hz,
            self.current_amp,
            self.started && sample < self.phrase_release(),
        )
    }

    pub(crate) fn harmonic_impulse_due(&self, sample: Tick) -> bool {
        if self.prototype.blocked() {
            return false;
        }
        sample >= self.envelope.onset
            && sample < self.envelope.release_end
            && (self.pending_impulse_energy > 0.
                || self
                    .pending_trigger
                    .is_some_and(|trigger| sample >= trigger.at_tick))
    }
}

/// Fast per-sample noise via splitmix64, returns value in [-1, 1].
fn fast_noise(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^= z >> 31;
    // Map to [-1, 1]
    (z as i64 as f64 / i64::MAX as f64) as f32
}

fn smooth_step(current: f32, target: f32, alpha: f32) -> f32 {
    if !current.is_finite() {
        return target;
    }
    if !target.is_finite() {
        return current;
    }
    current + alpha * (target - current)
}

fn smoothing_alpha(dt: f32, tau_sec: f32) -> f32 {
    if !dt.is_finite() || dt <= 0.0 {
        return 1.0;
    }
    if !tau_sec.is_finite() || tau_sec <= 0.0 {
        return 1.0;
    }
    let alpha = 1.0 - (-dt / tau_sec).exp();
    if alpha.is_finite() {
        alpha.clamp(0.0, 1.0)
    } else {
        1.0
    }
}

fn impulse_boost_decay(dt: f32) -> f32 {
    if !dt.is_finite() || dt <= 0.0 {
        return 0.0;
    }
    (-dt / SINE_IMPULSE_BOOST_DECAY_SEC).exp().clamp(0.0, 1.0)
}

pub fn default_release_ticks(time: Timebase) -> Tick {
    let release_sec = 0.01;
    sec_to_tick_at_least_one(time, release_sec)
}

fn default_attack_ticks(time: Timebase) -> Tick {
    let attack_sec = 0.01;
    sec_to_tick_at_least_one(time, attack_sec)
}

fn sec_to_tick_at_least_one(time: Timebase, sec: f32) -> Tick {
    if !sec.is_finite() || sec <= 0.0 {
        return 1;
    }
    let ticks = time.sec_to_tick(sec as f64);
    if ticks < 1 { 1 } else { ticks }
}

fn default_body_snapshot() -> BodySnapshot {
    BodySnapshot {
        kind: BodyKind::Sine,
        attack_noise: 0.,
        amp_scale: 1.0,
        brightness: 0.0,
        inharmonic: 0.0,
        spread: 0.0,
        unison: 1,
        motion: 0.0,
        ratios: None,
    }
}

/// Share the renderer envelope law with local action previews.
pub(crate) fn preview_envelope(
    time: Timebase,
    onset: Tick,
    duration: Tick,
    adsr: Option<ToneAdsr>,
) -> Envelope {
    let (attack_ticks, decay_ticks, sustain_level, release_ticks) = if let Some(adsr) = adsr {
        let attack = sec_to_tick_at_least_one(time, adsr.attack_sec.max(0.0));
        let s = adsr.sustain_level.clamp(0.0, 1.0);
        let decay = if s < 1.0 {
            sec_to_tick_at_least_one(time, adsr.decay_sec.max(0.0))
        } else {
            0
        };
        let release = sec_to_tick_at_least_one(time, adsr.release_sec.max(0.0));
        (attack, decay, s, release)
    } else {
        (
            default_attack_ticks(time),
            0,
            1.0f32,
            default_release_ticks(time),
        )
    };
    let decay_lambda = if decay_ticks > 0 {
        6.908 / decay_ticks as f32
    } else {
        0.0
    };

    let (hold_end, release_end) = if duration == Tick::MAX {
        (Tick::MAX, Tick::MAX)
    } else {
        let hold_end = onset.saturating_add(duration);
        let release_end = hold_end.saturating_add(release_ticks);
        (hold_end, release_end)
    };

    Envelope {
        onset,
        hold_end,
        release_end,
        attack_ticks,
        decay_ticks,
        sustain_level,
        decay_lambda,
        release_ticks,
        replacement_level: None,
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "research")]
    mod research {
        use super::*;

        #[test]
        fn support_action_new_onset_uses_prediction_api_and_rejects_native_before_and_after_on() {
            use crate::life::support_action::{Action, Body, tests::fixture};
            let tb = Timebase {
                fs: 48000.,
                hop: 512,
            };
            let rhythms = MeterState::default();
            let spec = RenderModulatorSpec::Unmodulated;
            let mut tone = Tone::from_parts(
                tb,
                512,
                Tick::MAX,
                220.,
                0.2,
                None,
                Some(spec.clone()),
                None,
            )
            .unwrap();
            let known = tone
                .preview_new_energy(
                    tb,
                    512,
                    Tick::MAX,
                    0.2,
                    1.,
                    None,
                    spec.clone(),
                    &rhythms,
                    false,
                )
                .unwrap();
            assert_eq!(known.control.unwrap().starts_at, Some(512));
            assert_eq!(known.at(511, None), Some(0.));
            assert!(known.at(1024, None).unwrap() > 0.);
            {
                let mut context = fixture();
                context.body = Body::Silent;
                context.onset = tone.preview_new_energy(
                    tb,
                    512,
                    Tick::MAX,
                    0.2,
                    1.,
                    None,
                    spec.clone(),
                    &rhythms,
                    true,
                );
                assert!(context.onset.is_none());
                assert_eq!(context.choose(512, 2048, Action::Onset), Action::Onset);
                tone.enable_phase3();
                tone.render_tick(512, tb.fs, 1. / tb.fs, &rhythms);
                context.body = Body::Unknown;
                context.onset = tone.preview_new_energy(
                    tb,
                    1024,
                    Tick::MAX,
                    0.2,
                    1.,
                    None,
                    spec,
                    &rhythms,
                    true,
                );
                assert!(context.onset.is_none());
                assert_eq!(
                    context.choose(1024, 2048, Action::Continue),
                    Action::Continue
                );
            }
        }

        #[test]
        fn phrase_boundary_gain_survives_updates_clone_reset_and_prediction() {
            use crate::life::tone_energy::ToneEnergy;
            let time = Timebase { fs: 8000., hop: 64 };
            let mut plain = Tone::from_parts(
                time,
                0,
                4000,
                293.,
                0.2,
                None,
                Some(RenderModulatorSpec::Unmodulated),
                Some(ToneAdsr {
                    attack_sec: 0.,
                    decay_sec: 0.,
                    sustain_level: 1.,
                    release_sec: 0.1,
                }),
            )
            .unwrap();
            plain.arm_onset_trigger(1.);
            let mut soft = plain.clone();
            soft.phrase_state.phrase_gain = 0.8;
            let mut probe = plain.clone();
            probe.reset_representative(&soft, 293.);
            assert_eq!(probe.phrase_state.phrase_gain, 0.8);
            let rhythms = MeterState::default();
            for tone in [&mut plain, &mut soft] {
                tone.set_smoothing_tau_sec(0.05);
                tone.schedule_update(
                    600,
                    ToneUpdate {
                        target_amp: Some(0.4),
                        ..Default::default()
                    },
                );
            }
            let mut forecast = None;
            let mut power = [0_f64; 2];
            for tick in 0..4800 {
                if tick == 512 {
                    let (_, amplitude, envelope) = soft.prediction_parameters(None);
                    forecast = Some(ToneEnergy {
                        amplitude,
                        envelope,
                        control: Some(soft.prediction_control(tick, &rhythms)),
                        sine: soft.prediction_sine(tick),
                        bank: soft.prediction_bank(tick, &rhythms),
                        scheduled_release: None,
                    });
                    assert!(forecast.as_ref().unwrap().sine.is_some());
                }
                for tone in [&mut plain, &mut soft] {
                    tone.apply_updates_if_due(tick);
                }
                let a = plain.render_tick(tick, time.fs, 1. / time.fs, &rhythms);
                let b = soft.render_tick(tick, time.fs, 1. / time.fs, &rhythms);
                assert_eq!(b, a * 0.8);
                power[0] += f64::from(a).powi(2);
                power[1] += f64::from(b).powi(2);
                if let Some(f) = &forecast {
                    let predicted = f.sine_point(tick, None).unwrap().0[1];
                    assert!((predicted - f64::from(b)).abs() < 0.002);
                }
            }
            assert!(power[0] > 0.);
            assert!((power[1] / power[0] - 0.64).abs() < 1e-6);
            let mut pending = plain.clone();
            pending.phrase_state.phrase = Some(crate::life::phrase_boundary::PhraseTone {
                reservation: Some(crate::life::phrase_boundary::Reservation {
                    voice: 2,
                    generation: 7,
                    tone: 7,
                    confirming_seq: 11,
                    confirming_tone: 6,
                    known: 0,
                    expires: 100,
                    gain: 0.8,
                }),
            });
            assert!(!pending.supports_self_model());
            assert!(pending.prediction_sine(0).is_none());
            assert!(pending.prediction_bank(0, &rhythms).is_none());
        }

        #[test]
        fn phase3_flat_unit_hold_matches_legacy_pcm_without_changing_release_rules() {
            let time = Timebase {
                fs: 48_000.0,
                hop: 64,
            };
            let rhythms = MeterState::default();
            for kind in [BodyKind::Sine, BodyKind::Harmonic] {
                let hold = time.sec_to_tick(0.25);
                let mut legacy = Tone::from_parts(
                    time,
                    0,
                    hold,
                    220.0,
                    1.0,
                    Some(BodySnapshot {
                        kind,
                        brightness: 0.7,
                        ..default_body_snapshot()
                    }),
                    Some(RenderModulatorSpec::Unmodulated),
                    Some(ToneAdsr {
                        attack_sec: 0.0,
                        decay_sec: 0.0,
                        sustain_level: 1.0,
                        release_sec: 0.05,
                    }),
                )
                .unwrap();
                legacy.seed_modal_phases(73);
                legacy.arm_onset_trigger(1.0);
                let mut native = legacy.clone();
                native.enable_phase3();
                let mut release_differences = 0;
                let mut maximum = 0.0_f32;
                for tick in 0..native.envelope.release_end + 1 {
                    let a = legacy.render_tick(tick, time.fs, 1.0 / time.fs, &rhythms);
                    let b = native.render_tick(tick, time.fs, 1.0 / time.fs, &rhythms);
                    if tick < hold {
                        assert_eq!(a.to_bits(), b.to_bits(), "{kind:?} hold tick={tick}");
                    } else {
                        release_differences += usize::from(a.to_bits() != b.to_bits());
                        maximum = maximum.max((a - b).abs());
                    }
                }
                println!(
                    "OSCILLATOR_PCM_SCOPE {}",
                    serde_json::json!({
                        "body": format!("{kind:?}"), "hold_bit_identical_frames": hold, "hold_first_tick": 0,
                        "release_different_frames": release_differences,
                        "release_max_absolute_difference": maximum,
                    })
                );
            }
        }

        #[test]
        fn phase3_oscillator_amplitudes_match_legacy() {
            let time = Timebase {
                fs: 48_000.0,
                hop: 64,
            };
            let rhythms = MeterState::default();
            let mut cases = Vec::new();
            for attack in [0.0, 0.005, 0.010, 0.024, 0.2] {
                for release in [0.0, 0.01, 0.1, 0.26, 2.5] {
                    for rekick in [false, true] {
                        for drive in [0.0, 1.25] {
                            cases.push((attack, release, rekick, drive, 0.55));
                        }
                    }
                }
            }
            // Preserve the earlier isolated release definition, with steady level A.
            for release in [0.0, 0.01, 0.1, 0.26, 2.5] {
                cases.push((0.0, release, false, 0.0, 1.0));
            }
            for kind in [BodyKind::Sine, BodyKind::Harmonic] {
                for &(attack, release, rekick, drive, sustain) in &cases {
                    let hold = time.sec_to_tick(1.2);
                    let mut old = Tone::from_parts(
                        time,
                        0,
                        hold,
                        220.0,
                        0.2,
                        Some(BodySnapshot {
                            kind,
                            brightness: 0.7,
                            ..default_body_snapshot()
                        }),
                        None,
                        Some(ToneAdsr {
                            attack_sec: attack,
                            decay_sec: 0.1,
                            sustain_level: sustain,
                            release_sec: release,
                        }),
                    )
                    .unwrap();
                    old.seed_modal_phases(73);
                    old.set_continuous_drive(drive);
                    old.arm_onset_trigger(1.0);
                    let mut new = old.clone();
                    new.enable_phase3();
                    let off = new.envelope.release_end;
                    let decay_start = new.envelope.attack_ticks;
                    let mut max_difference = 0.0_f32;
                    let mut pcm_differences = 0_u64;
                    let mut pcm_max_difference = 0.0_f32;
                    let mut peak80 = [0.0_f32; 2];
                    let mut peak_onset = [0.0_f32; 2];
                    let mut minus60 = [None; 2];
                    let mut decay90 = [None; 2];
                    let mut decay10 = [None; 2];
                    let mut decay_end_amplitude = [0.0; 2];
                    for tick in 0..off + 4800 {
                        if rekick && tick == time.sec_to_tick(0.24) {
                            // Exercise additive Sine saturation and Harmonic drive saturation.
                            old.trigger_impulse(6.0);
                            new.trigger_impulse(6.0);
                        }
                        let pcm = [
                            old.render_tick(tick, time.fs, 1.0 / time.fs, &rhythms),
                            new.render_tick(tick, time.fs, 1.0 / time.fs, &rhythms),
                        ];
                        pcm_differences += u64::from(pcm[0].to_bits() != pcm[1].to_bits());
                        pcm_max_difference = pcm_max_difference.max((pcm[0] - pcm[1]).abs());
                        let amplitudes = [old.radiated_amplitude, new.radiated_amplitude];
                        assert!(pcm.iter().chain(amplitudes.iter()).all(|v| v.is_finite()));
                        max_difference = max_difference.max((amplitudes[0] - amplitudes[1]).abs());
                        for i in 0..2 {
                            if tick < 3840 {
                                peak80[i] = peak80[i].max(pcm[i].abs());
                            }
                            if tick < decay_start + 3840 {
                                peak_onset[i] = peak_onset[i].max(pcm[i].abs());
                            }
                            if tick >= hold
                                && minus60[i].is_none()
                                && f64::from(amplitudes[i]) <= 0.2 / 1000.0
                            {
                                minus60[i] = Some(tick - hold);
                            }
                            if sustain < 1.0 && tick >= decay_start {
                                let excess = (f64::from(amplitudes[i]) - 0.2 * f64::from(sustain))
                                    / (0.2 * (1.0 - f64::from(sustain)));
                                if decay90[i].is_none() && excess <= 0.9 {
                                    decay90[i] = Some(tick - decay_start);
                                }
                                if decay10[i].is_none() && excess <= 0.1 {
                                    decay10[i] = Some(tick - decay_start);
                                }
                            }
                            if tick == decay_start + new.envelope.decay_ticks {
                                decay_end_amplitude[i] = amplitudes[i];
                            }
                        }
                        if tick >= off {
                            assert_eq!(pcm[1], 0.0, "oscillator radiated after Off");
                            assert_eq!(new.residual_bound(tick), Some(0.0));
                            assert!(!new.is_done(tick), "Off implicitly disposed the handle");
                        }
                    }
                    assert_eq!(
                        max_difference, 0.0,
                        "{kind:?} attack={attack} release={release}"
                    );
                    assert_eq!(minus60[0], minus60[1]);
                    assert_eq!(decay90[0], decay90[1]);
                    assert_eq!(decay10[0], decay10[1]);
                    new.retire_phase3();
                    assert!(new.is_done(off + 4800));
                    println!(
                        "OSCILLATOR_AMPLITUDE {}",
                        serde_json::json!({
                            "body": format!("{kind:?}"), "attack": attack, "release": release,
                            "sustain": sustain, "rekick": rekick, "drive": drive,
                            "max_amplitude_difference": max_difference, "frames": off + 4800,
                            "pcm_different_frames": pcm_differences, "pcm_max_absolute_difference": pcm_max_difference,
                            "release_minus60_samples": minus60, "decay90_samples": decay90,
                            "decay10_samples": decay10, "decay_end_amplitude": decay_end_amplitude,
                            "peak80": peak80, "peak_onset": peak_onset,
                        })
                    );
                }
            }
        }

        #[test]
        fn phase3_harmonic_spectral_burst_matches_legacy_and_freezes_at_off() {
            let time = Timebase {
                fs: 48_000.0,
                hop: 64,
            };
            let rhythms = MeterState::default();
            for attack_sec in [0.0, 0.005, 0.010, 0.024, 0.2] {
                for continuous_drive in [0.0, 1.25] {
                    let mut old = Tone::from_parts(
                        time,
                        0,
                        time.sec_to_tick(0.4),
                        220.0,
                        0.2,
                        Some(BodySnapshot {
                            kind: BodyKind::Harmonic,
                            brightness: 0.7,
                            ..default_body_snapshot()
                        }),
                        None,
                        Some(ToneAdsr {
                            attack_sec,
                            decay_sec: 0.1,
                            sustain_level: 0.55,
                            release_sec: 0.1,
                        }),
                    )
                    .unwrap();
                    old.set_continuous_drive(continuous_drive);
                    old.seed_modal_phases(73);
                    old.arm_onset_trigger(1.0);
                    let mut new = old.clone();
                    new.enable_phase3();
                    let off = new.envelope.release_end;
                    let mut frozen = None;
                    let mut checkpoints = Vec::new();
                    let mut frozen_gains = Vec::new();
                    let mut tail_peak = 0.0_f32;
                    for tick in 0..off + time.sec_to_tick(0.1) {
                        // The driven case also checks an independent later spectral burst.
                        if continuous_drive > 0.0 && tick == time.sec_to_tick(0.24) {
                            old.trigger_impulse(0.4);
                            new.trigger_impulse(0.4);
                        }
                        if tick == off + 1 {
                            new.trigger_impulse(1.0);
                        }
                        let old_pcm = old.render_tick(tick, time.fs, 1.0 / time.fs, &rhythms);
                        let new_pcm = new.render_tick(tick, time.fs, 1.0 / time.fs, &rhythms);
                        assert!(old_pcm.is_finite() && new_pcm.is_finite());
                        let AnyBackend::Oscillator(old_bank) = &old.backend else {
                            unreachable!()
                        };
                        let AnyBackend::Oscillator(new_bank) = &new.backend else {
                            unreachable!()
                        };
                        let (old_env, _) = old_bank.spectral_state_for_test();
                        let (new_env, new_gains) = new_bank.spectral_state_for_test();
                        if tick < off {
                            assert_eq!(old_env, new_env, "spectral state at tick {tick}");
                            if tick == 0 {
                                assert_eq!(new_env, 1.0, "ADSR suppressed the onset burst");
                            }
                            if tick == off - 1 {
                                frozen = Some(new_env);
                                frozen_gains.extend_from_slice(new_gains);
                            }
                        } else {
                            assert_eq!(Some(new_env), frozen, "Off changed spectral state");
                            assert_eq!(new_gains, frozen_gains, "Off changed partial gains");
                            tail_peak = tail_peak.max(new_pcm.abs());
                        }
                        if [0, 3840, 9600, off - 1, off, off + 4799].contains(&tick) {
                            checkpoints.push(serde_json::json!({
                                "tick": tick, "old_env": old_env, "new_env": new_env,
                            }));
                        }
                    }
                    assert_eq!(tail_peak, 0.0, "oscillator radiated after Off");
                    println!(
                        "M3R_SPECTRAL {}",
                        serde_json::json!({
                            "attack_sec": attack_sec, "continuous_drive": continuous_drive,
                            "open_samples": off,
                            "closed_samples": 4800, "open_max_abs_difference": 0.0,
                            "closed_max_abs_state_change": 0.0,
                            "closed_max_abs_gain_change": 0.0, "checkpoints": checkpoints,
                        })
                    );
                }
            }
        }

        #[test]
        fn phase3_preserves_explicit_motion_and_has_no_implicit_motion() {
            let time = Timebase {
                fs: 48_000.0,
                hop: 64,
            };
            let adsr = ToneAdsr {
                attack_sec: 0.0,
                decay_sec: 0.0,
                sustain_level: 1.0,
                release_sec: 0.1,
            };
            let make = |motion| {
                let mut tone = Tone::from_parts(
                    time,
                    0,
                    Tick::MAX,
                    220.0,
                    0.2,
                    Some(BodySnapshot {
                        kind: BodyKind::Harmonic,
                        motion,
                        ..default_body_snapshot()
                    }),
                    None,
                    Some(adsr),
                )
                .unwrap();
                tone.enable_phase3();
                tone.seed_modal_phases(73);
                tone.arm_onset_trigger(1.0);
                tone
            };
            let motion = crate::scenario::control::TimbreControl::default().motion;
            assert_eq!(motion, 0.0);
            let mut default = make(motion);
            let mut zero = make(0.0);
            let mut explicit = make(0.2);
            let mut differs = false;
            for tick in 0..24_000 {
                let rhythms = MeterState::default();
                let sample = default.render_tick(tick, time.fs, 1.0 / time.fs, &rhythms);
                assert_eq!(
                    sample,
                    zero.render_tick(tick, time.fs, 1.0 / time.fs, &rhythms)
                );
                differs |= sample != explicit.render_tick(tick, time.fs, 1.0 / time.fs, &rhythms);
            }
            assert!(differs, "explicit composer motion was erased");
        }

        #[test]
        fn phase3_hold_release_pitch_and_future_residual_are_separate() {
            for fs in [44_100.0, 48_000.0, 96_000.0] {
                for kind in [BodyKind::Sine, BodyKind::Harmonic, BodyKind::Modal] {
                    let time = Timebase { fs, hop: 64 };
                    let body = BodySnapshot {
                        kind,
                        motion: 0.2,
                        ..default_body_snapshot()
                    };
                    let adsr = ToneAdsr {
                        attack_sec: 0.001,
                        decay_sec: 0.0,
                        sustain_level: 1.0,
                        release_sec: 0.005,
                    };
                    let mut tone = Tone::from_parts(
                        time,
                        0,
                        Tick::MAX,
                        220.0,
                        0.2,
                        Some(body),
                        None,
                        Some(adsr),
                    )
                    .unwrap();
                    tone.enable_phase3();
                    tone.seed_modal_phases(73);
                    tone.arm_onset_trigger(1.0);
                    let close_request = time.sec_to_tick(0.2);
                    let mut hold_peak = 0.0_f32;
                    for tick in 0..close_request {
                        if tick == close_request / 2 {
                            assert!(tone.schedule_update(
                                tick,
                                ToneUpdate {
                                    target_freq_hz: Some(330.0),
                                    ..Default::default()
                                }
                            ));
                        }
                        tone.apply_updates_if_due(tick);
                        let y = tone.render_tick(tick, fs, 1.0 / fs, &MeterState::default());
                        if tick > close_request / 2 {
                            hold_peak = hold_peak.max(y.abs());
                        }
                    }
                    assert!(hold_peak > 1e-4, "{kind:?} sustained/struck voice vanished");
                    assert_eq!(tone.debug_current_freq_hz(), 330.0);
                    tone.note_off(close_request);
                    let close = tone.envelope.release_end;
                    // A release-ramp Update is still an open-handle operation.
                    assert!(tone.schedule_update(
                        close - 1,
                        ToneUpdate {
                            target_freq_hz: Some(440.0),
                            ..Default::default()
                        }
                    ));
                    for tick in close_request..=close {
                        tone.apply_updates_if_due(tick);
                        tone.render_tick(tick, fs, 1.0 / fs, &MeterState::default());
                    }
                    assert_eq!(tone.debug_current_freq_hz(), 440.0);
                    assert!(!tone.is_done(close));
                    let bound = tone.residual_bound(close + 1).unwrap();
                    if kind == BodyKind::Modal {
                        assert!(
                            bound.is_finite()
                                && bound > f64::from(crate::life::voice::Voice::AMP_EPS)
                        );
                    } else {
                        assert_eq!(bound, 0.0);
                    }
                    let mut control = tone.clone();
                    assert!(!tone.schedule_update(
                        close + 1,
                        ToneUpdate {
                            target_freq_hz: Some(880.0),
                            target_amp: Some(0.0),
                            continuous_drive: Some(10.0)
                        }
                    ));
                    tone.trigger_impulse(10.0);
                    let mut tail_peak = 0.0_f32;
                    for tick in close + 1..close + time.sec_to_tick(1.3) {
                        tone.apply_updates_if_due(tick);
                        let y = tone.render_tick(tick, fs, 1.0 / fs, &MeterState::default());
                        let expected =
                            control.render_tick(tick, fs, 1.0 / fs, &MeterState::default());
                        assert_eq!(y.to_bits(), expected.to_bits());
                        assert!(
                            f64::from(y.abs()) <= bound,
                            "future PCM exceeded {kind:?} bound"
                        );
                        tail_peak = tail_peak.max(y.abs());
                    }
                    if kind == BodyKind::Modal {
                        assert!(tail_peak > 1e-6, "Modal lost its free tail");
                    } else {
                        assert_eq!(tail_peak, 0.0);
                    }
                    tone.retire_phase3();
                    assert!(tone.is_done(close + time.sec_to_tick(1.3)));
                    assert_eq!(tone.debug_current_freq_hz(), 440.0);
                    assert!(
                        tone.residual_bound(close + time.sec_to_tick(1.3)).unwrap()
                            < f64::from(crate::life::voice::Voice::AMP_EPS)
                    );
                    assert!(!tone.supports_self_model());
                    assert!(tone.prediction_sine(close).is_none());
                    assert!(
                        tone.prediction_bank(close, &MeterState::default())
                            .is_none()
                    );
                }
            }
        }

        #[test]
        fn phase3_rejects_entire_invalid_update_and_prevents_old_energy_prior() {
            let time = Timebase {
                fs: 48_000.0,
                hop: 64,
            };
            let mut tone =
                Tone::from_parts(time, 0, Tick::MAX, 220.0, 0.2, None, None, None).unwrap();
            tone.enable_phase3();
            assert!(!tone.schedule_update(
                0,
                ToneUpdate {
                    target_freq_hz: Some(440.0),
                    target_amp: Some(f32::NAN),
                    continuous_drive: None
                }
            ));
            tone.apply_updates_if_due(0);
            assert_eq!(tone.debug_target_freq_hz(), 220.0);
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                    || tone.prediction_parameters(None)
                ))
                .is_err()
            );
        }
    }

    use super::*;

    #[test]
    fn issued_envelope_preserves_attack_tail_and_snapshot_identity() {
        let time = Timebase { fs: 1000., hop: 4 };
        let mut tone = Tone::from_parts(
            time,
            10,
            40,
            220.,
            0.2,
            None,
            None,
            Some(ToneAdsr {
                attack_sec: 0.01,
                decay_sec: 0.,
                sustain_level: 1.,
                release_sec: 1.,
            }),
        )
        .unwrap();
        let frozen = tone.prediction_parameters(None).2;
        let released = tone.prediction_parameters(Some(15)).2;
        assert_eq!((frozen.hold_end, frozen.release_end), (50, 1050));
        assert_eq!((released.hold_end, released.release_end), (15, 1015));
        // The renderer shortens its attack to the actual hold duration.
        for (tick, expected) in [
            (9, 0.),
            (10, 0.2),
            (14, 1.),
            (15, 1.),
            (515, 0.5),
            (1015, 0.),
        ] {
            assert_eq!(released.gain_at(tick), expected);
        }
        assert_eq!(frozen.gain_at(10), 0.1);
        tone.note_off(15);
        assert_eq!(tone.prediction_parameters(None).2, released);
        assert_eq!(tone.prediction_parameters(Some(100)).2, released);
        tone.note_on(20);
        assert_eq!(frozen.onset, 10);
        assert_eq!(released.onset, 10);
        assert_eq!(tone.onset(), 20);
    }

    #[test]
    fn indefinite_envelope_release_and_saturated_end_remain_bounded() {
        let time = Timebase { fs: 1000., hop: 4 };
        let mut tone = Tone::from_parts(
            time,
            10,
            Tick::MAX,
            220.,
            0.2,
            None,
            None,
            Some(ToneAdsr {
                attack_sec: 0.01,
                decay_sec: 0.,
                sustain_level: 1.,
                release_sec: 1.,
            }),
        )
        .unwrap();
        let held = tone.prediction_parameters(None).2;
        assert_eq!((held.hold_end, held.release_end), (Tick::MAX, Tick::MAX));
        assert_eq!(held.gain_at(Tick::MAX - 1), 1.);
        let saturated = tone.prediction_parameters(Some(Tick::MAX - 10)).2;
        assert_eq!(saturated.release_end, Tick::MAX);
        assert_eq!(saturated.gain_at(Tick::MAX - 1), 0.001);
        assert_eq!(saturated.gain_at(Tick::MAX), 0.);
        tone.note_off(30);
        assert_eq!(tone.end_tick(), 1030);
        assert_eq!(tone.gain_at(530), 0.5);
        assert_eq!(tone.gain_at(1030), 0.);
        assert_eq!(held.gain_at(1030), 1.);
    }

    #[test]
    fn spawn_does_not_sound_until_triggered() {
        let tb = Timebase {
            fs: 48_000.0,
            hop: 64,
        };
        let mut tone =
            Tone::from_parts(tb, 0, Tick::MAX, 440.0, 0.5, None, None, None).expect("tone");

        let mut rhythms = MeterState::default();
        let mut out = vec![0.0f32; tb.hop];
        tone.render_block(0, tb.fs, 1.0 / tb.fs, &mut rhythms, &mut out);
        assert!(out.iter().all(|s| s.abs() <= 1e-6));

        tone.trigger_impulse(1.0);
        let mut rhythms = MeterState::default();
        let mut out = vec![0.0f32; tb.hop];
        tone.render_block(0, tb.fs, 1.0 / tb.fs, &mut rhythms, &mut out);
        assert!(out.iter().any(|s| s.abs() > 1e-6));
    }

    #[test]
    fn continuous_drive_does_not_start_sine_without_impulse() {
        let tb = Timebase {
            fs: 48_000.0,
            hop: 64,
        };
        let mut tone =
            Tone::from_parts(tb, 0, Tick::MAX, 440.0, 0.5, None, None, None).expect("tone");
        tone.set_continuous_drive(0.01);

        let dt = 1.0 / tb.fs;
        let blocks = 64;
        let mut last_block = vec![0.0f32; tb.hop];
        for b in 0..blocks {
            let tick = (b * tb.hop) as Tick;
            let mut rhythms = MeterState::default();
            tone.render_block(tick, tb.fs, dt, &mut rhythms, &mut last_block);
        }
        assert!(last_block.iter().all(|s| s.abs() <= 1e-6));
    }

    #[test]
    fn harmonic_continuous_drive_sustains_after_first_impulse() {
        let tb = Timebase {
            fs: 48_000.0,
            hop: 64,
        };
        let harmonic = BodySnapshot {
            kind: BodyKind::Harmonic,
            attack_noise: 0.,
            amp_scale: 1.0,
            brightness: 0.6,
            inharmonic: 0.0,
            spread: 0.0,
            unison: 1,
            motion: 0.0,
            ratios: None,
        };
        let mut tone = Tone::from_parts(tb, 0, Tick::MAX, 220.0, 0.5, Some(harmonic), None, None)
            .expect("tone");
        tone.set_continuous_drive(0.03);
        tone.trigger_impulse(1.0);
        let dt = 1.0 / tb.fs;
        let blocks = (2.0 * tb.fs as f64 / tb.hop as f64) as usize;
        let mut last_block = vec![0.0f32; tb.hop];
        for b in 0..blocks {
            let tick = (b * tb.hop) as Tick;
            let mut rhythms = MeterState::default();
            tone.render_block(tick, tb.fs, dt, &mut rhythms, &mut last_block);
        }
        let peak = last_block.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(
            peak > 1e-4,
            "harmonic sustain drive should keep energy; peak={peak}"
        );
    }

    #[test]
    fn harmonic_note_without_continuous_drive_stays_audible() {
        let tb = Timebase {
            fs: 48_000.0,
            hop: 64,
        };
        let harmonic = BodySnapshot {
            kind: BodyKind::Harmonic,
            attack_noise: 0.,
            amp_scale: 1.0,
            brightness: 0.6,
            inharmonic: 0.0,
            spread: 0.0,
            unison: 1,
            motion: 0.0,
            ratios: None,
        };
        let mut tone = Tone::from_parts(tb, 0, Tick::MAX, 220.0, 0.5, Some(harmonic), None, None)
            .expect("tone");
        tone.trigger_impulse(1.0);
        let dt = 1.0 / tb.fs;
        let blocks = (2.0 * tb.fs as f64 / tb.hop as f64) as usize;
        let mut last_block = vec![0.0f32; tb.hop];
        for b in 0..blocks {
            let tick = (b * tb.hop) as Tick;
            let mut rhythms = MeterState::default();
            tone.render_block(tick, tb.fs, dt, &mut rhythms, &mut last_block);
        }
        let peak = last_block.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(
            peak > 1e-4,
            "harmonic note should remain audible; peak={peak}"
        );
    }

    #[test]
    fn sine_reimpulse_adds_short_boost() {
        let tb = Timebase {
            fs: 48_000.0,
            hop: 64,
        };
        let mut tone =
            Tone::from_parts(tb, 0, Tick::MAX, 440.0, 0.5, None, None, None).expect("tone");
        let dt = 1.0 / tb.fs;
        let mut rhythms = MeterState::default();

        tone.trigger_impulse(1.0);
        let mut before = vec![0.0f32; tb.hop];
        tone.render_block(0, tb.fs, dt, &mut rhythms, &mut before);
        let before_peak = before.iter().map(|s| s.abs()).fold(0.0f32, f32::max);

        tone.trigger_impulse(1.0);
        let mut after = vec![0.0f32; tb.hop];
        tone.render_block(tb.hop as Tick, tb.fs, dt, &mut rhythms, &mut after);
        let after_peak = after.iter().map(|s| s.abs()).fold(0.0f32, f32::max);

        assert!(
            after_peak > before_peak,
            "re-impulse should add short sine boost: before={before_peak}, after={after_peak}"
        );
    }

    #[test]
    fn release_tick_update_applies_before_pending_updates_are_cleared() {
        let tb = Timebase {
            fs: 48_000.0,
            hop: 64,
        };
        let mut tone = Tone::from_parts(tb, 0, 8, 440.0, 0.5, None, None, None).expect("tone");
        tone.set_smoothing_tau_sec(0.0);
        tone.note_off(4);
        tone.schedule_update(
            4,
            ToneUpdate {
                target_freq_hz: None,
                target_amp: Some(0.25),
                continuous_drive: None,
            },
        );

        tone.apply_updates_if_due(4);

        assert!((tone.debug_target_amp() - 0.25).abs() < 1e-6);
        assert!((tone.debug_current_amp() - 0.25).abs() < 1e-6);
    }

    #[test]
    fn forecast_bounds_pending_updates_and_retains_amplitude_smoothing() {
        let tb = Timebase {
            fs: 8000.,
            hop: 400,
        };
        let mut tone = Tone::from_parts(tb, 0, 4000, 440., 0.5, None, None, None).unwrap();
        let rhythms = MeterState::default();
        tone.trigger_impulse(1.);
        let original = tone.prediction_control(0, &rhythms);
        assert_eq!(original.valid_until, None);
        tone.set_smoothing_tau_sec(0.05);
        tone.schedule_update(
            1600,
            ToneUpdate {
                target_freq_hz: Some(220.),
                target_amp: None,
                continuous_drive: None,
            },
        );
        tone.schedule_update(
            800,
            ToneUpdate {
                target_freq_hz: None,
                target_amp: Some(0.25),
                continuous_drive: None,
            },
        );
        let bounded = tone.prediction_control(0, &rhythms);
        assert_eq!(bounded.valid_until, Some(1600));
        assert_eq!(bounded.gain_at(799), original.gain_at(799));
        assert!(bounded.gain_at(799).unwrap() > 0.);
        assert_eq!(bounded.gain_at(800), original.gain_at(800));
        assert!(bounded.amplitude_at(800, 0.5).unwrap() < 0.5);
        assert!(bounded.known_on([0, 1600]));
        assert!(!bounded.known_on([0, 1601]));
        assert_eq!(tone.prediction_control(0, &rhythms), bounded);
        assert_eq!(
            tone.prediction_control(900, &rhythms).valid_until,
            Some(1600)
        );
        assert!(tone.prediction_sine(0).is_none());
        assert_eq!(tone.pending_updates.len(), 2);
        assert_eq!(tone.debug_target_amp(), 0.5);
        tone.apply_updates_if_due(800);
        assert_eq!(tone.debug_target_amp(), 0.25);
        let smoothing = tone.prediction_control(800, &rhythms);
        assert_eq!(smoothing.amplitude_smoothing.unwrap().current, 0.5);
        assert_eq!(smoothing.amplitude_smoothing.unwrap().target, 0.25);
        assert!(smoothing.amplitude_at(800, 0.5).unwrap() < 0.5);
        assert_eq!(smoothing.amplitude_at(1600, 0.5), None);
        tone.set_smoothing_tau_sec(0.);
        tone.schedule_update(
            800,
            ToneUpdate {
                target_freq_hz: None,
                target_amp: Some(0.25),
                continuous_drive: None,
            },
        );
        tone.apply_updates_if_due(800);
        assert_eq!(
            tone.prediction_control(800, &rhythms).valid_until,
            Some(1600)
        );
        assert_eq!(tone.pending_updates.len(), 1);
    }

    #[test]
    fn scheduled_amplitude_forecast_matches_renderer_order_and_release_clearing() {
        use crate::life::tone_energy::{ScheduledRelease, ToneEnergy};
        let mut amplitude_error = 0_f64;
        let mut waveform_error = 0_f64;
        let mut cases = 0;
        for fs in [8000., 48000.] {
            for tau in [0., 0.001, 0.05, 1., f32::MAX] {
                for onset in [0, 600] {
                    for releases in [
                        [None, None],
                        [Some((400, 700)), None],
                        [None, Some((700, 400))],
                        [Some((400, 500)), None],
                        [Some((600, 100)), Some((400, 900))],
                        [Some((400, 900)), Some((600, 100))],
                    ] {
                        let mut tone = Tone::from_parts(
                            Timebase { fs, hop: 64 },
                            onset,
                            1000 - onset,
                            293.,
                            0.2,
                            None,
                            None,
                            Some(ToneAdsr {
                                attack_sec: 0.,
                                decay_sec: 0.,
                                sustain_level: 1.,
                                release_sec: 1.,
                            }),
                        )
                        .unwrap();
                        tone.seed_modal_phases(7731);
                        tone.arm_onset_trigger(1.);
                        let rhythms = MeterState::default();
                        for tick in 0..256 {
                            tone.render_tick(tick, fs, 1. / fs, &rhythms);
                        }
                        tone.set_smoothing_tau_sec(tau);
                        // Out-of-order insertion, one overdue update, and two at the same sample.
                        for (at, target) in [(1200, 0.3), (100, 0.05), (500, 0.6), (500, -0.1)] {
                            tone.schedule_update(
                                at,
                                ToneUpdate {
                                    target_freq_hz: None,
                                    target_amp: Some(target),
                                    continuous_drive: None,
                                },
                            );
                        }
                        let releases = releases.map(|r| {
                            r.map(|(apply_at_sample, off_sample)| ScheduledRelease {
                                apply_at_sample,
                                off_sample,
                            })
                        });
                        let (_, amplitude, envelope) = tone.prediction_parameters(None);
                        let frozen = ToneEnergy {
                            amplitude,
                            envelope,
                            control: Some(tone.prediction_control(256, &rhythms)),
                            sine: tone.prediction_sine(256),
                            bank: tone.prediction_bank(256, &rhythms),
                            scheduled_release: releases[0],
                        };
                        assert!(frozen.sine.is_some());
                        assert_eq!(frozen.control.unwrap().amplitude_updates.unwrap().len, 4);
                        let saved = tone.prediction_control(256, &rhythms);
                        let control = frozen.control_for(releases[1]).unwrap();
                        assert!(control.known_on([256, 4000]));
                        let mut untouched = tone.clone();
                        for tick in 256..4000 {
                            for release in releases.into_iter().flatten() {
                                if tick == release.apply_at_sample {
                                    tone.note_off(release.off_sample);
                                    untouched.note_off(release.off_sample);
                                }
                            }
                            tone.apply_updates_if_due(tick);
                            untouched.apply_updates_if_due(tick);
                            let actual = tone.render_tick(tick, fs, 1. / fs, &rhythms);
                            assert_eq!(actual, untouched.render_tick(tick, fs, 1. / fs, &rhythms));
                            let error = (control.amplitude_at(tick, amplitude).unwrap()
                                - f64::from(tone.current_amp))
                            .abs();
                            amplitude_error = amplitude_error.max(error);
                            assert!(
                                error < 0.001,
                                "fs={fs}, tau={tau}, onset={onset}, tick={tick}, error={error}"
                            );
                            let error = (frozen.sine_point(tick, releases[1]).unwrap().0[1]
                                - f64::from(actual))
                            .abs();
                            waveform_error = waveform_error.max(error);
                            assert!(
                                error < 0.002,
                                "fs={fs}, tau={tau}, onset={onset}, tick={tick}, error={error}"
                            );
                        }
                        assert_eq!(frozen.control.unwrap(), saved);
                        cases += 1;
                    }
                }
            }
        }
        eprintln!(
            "SCHEDULED_AMPLITUDE cases={cases} amplitude_error={amplitude_error} waveform_error={waveform_error} control_bytes={} tone_energy_bytes={}",
            std::mem::size_of::<super::super::control_forecast::ControlForecast>(),
            std::mem::size_of::<ToneEnergy>()
        );
    }

    #[test]
    fn scheduled_amplitude_overflow_and_unknown_controls_bound_support() {
        use crate::life::tone_energy::{ScheduledRelease, ToneEnergy};
        let mut tone = Tone::from_parts(
            Timebase { fs: 8000., hop: 64 },
            0,
            4000,
            293.,
            0.2,
            None,
            None,
            None,
        )
        .unwrap();
        let rhythms = MeterState::default();
        for at in [300, 400, 500, 600, 700, 800] {
            tone.schedule_update(
                at,
                ToneUpdate {
                    target_freq_hz: None,
                    target_amp: Some(0.4),
                    continuous_drive: None,
                },
            );
        }
        let (_, amplitude, envelope) = tone.prediction_parameters(None);
        let frozen = ToneEnergy {
            amplitude,
            envelope,
            control: Some(tone.prediction_control(256, &rhythms)),
            sine: None,
            bank: None,
            scheduled_release: None,
        };
        let control = frozen.control_for(None).unwrap();
        assert_eq!(control.valid_until, Some(700));
        assert!(control.known_on([256, 700]));
        assert!(!control.known_on([256, 701]));
        for (off_sample, supported) in [(699, true), (700, false), (701, false)] {
            let released = frozen
                .control_for(Some(ScheduledRelease {
                    apply_at_sample: 640,
                    off_sample,
                }))
                .unwrap();
            assert_eq!(released.known_on([256, 1000]), supported);
        }
        for update in [
            ToneUpdate {
                target_freq_hz: Some(220.),
                target_amp: Some(0.1),
                continuous_drive: None,
            },
            ToneUpdate {
                target_freq_hz: None,
                target_amp: Some(0.1),
                continuous_drive: Some(0.1),
            },
        ] {
            let mut unsupported = tone.clone();
            unsupported.schedule_update(450, update);
            assert_eq!(
                unsupported.prediction_control(256, &rhythms).valid_until,
                Some(450)
            );
        }
        tone.pending_updates.clear();
        tone.schedule_update(
            300,
            ToneUpdate {
                target_freq_hz: None,
                target_amp: Some(f32::NAN),
                continuous_drive: None,
            },
        );
        assert_eq!(
            tone.prediction_control(256, &rhythms).amplitude_updates,
            None
        );
        assert_eq!(tone.prediction_control(256, &rhythms).valid_until, None);
    }

    #[test]
    fn pending_updates_past_the_tick_stay_queued_until_due() {
        let tb = Timebase {
            fs: 48_000.0,
            hop: 64,
        };
        let mut tone = Tone::from_parts(tb, 0, 1_000, 440.0, 0.5, None, None, None).expect("tone");
        tone.set_smoothing_tau_sec(0.0);
        let amp_update = |amp: f32| ToneUpdate {
            target_freq_hz: None,
            target_amp: Some(amp),
            continuous_drive: None,
        };
        tone.schedule_update(4, amp_update(0.25));
        tone.schedule_update(12, amp_update(0.75));

        tone.apply_updates_if_due(4);
        assert!(
            (tone.debug_target_amp() - 0.25).abs() < 1e-6,
            "only the due update applies"
        );

        tone.apply_updates_if_due(12);
        assert!(
            (tone.debug_target_amp() - 0.75).abs() < 1e-6,
            "the deferred update must survive the earlier pass"
        );
    }

    #[test]
    fn adsr_gain_follows_attack_decay_sustain_release() {
        let tb = Timebase { fs: 1000.0, hop: 4 };
        let adsr = ToneAdsr {
            attack_sec: 0.01,
            decay_sec: 0.02,
            sustain_level: 0.5,
            release_sec: 0.01,
        };
        let mut tone =
            Tone::from_parts(tb, 0, 100, 440.0, 1.0, None, None, Some(adsr)).expect("tone");
        tone.trigger_impulse(1.0);

        // Attack phase: gain ramps 0 → 1 over ~10 ticks
        let g_mid_attack = tone.gain_at(5);
        assert!(
            g_mid_attack > 0.0 && g_mid_attack < 1.0,
            "mid-attack: {g_mid_attack}"
        );

        // After attack (tick 10): gain should be ~1.0
        let g_attack_end = tone.gain_at(10);
        assert!(g_attack_end > 0.95, "attack end: {g_attack_end}");

        // After decay (tick 30 = 10 attack + 20 decay): close to sustain 0.5
        let g_sustain = tone.gain_at(35);
        assert!((g_sustain - 0.5).abs() < 0.05, "sustain level: {g_sustain}");

        // Release: note_off at tick 50
        tone.note_off(50);
        // Right after release starts
        let g_release_start = tone.gain_at(51);
        assert!(
            g_release_start > 0.0 && g_release_start < 0.5,
            "release start: {g_release_start}"
        );

        // After release_end
        let g_done = tone.gain_at(61);
        assert!(g_done == 0.0, "after release end: {g_done}");
    }

    #[test]
    fn no_adsr_preserves_original_behavior() {
        let tb = Timebase { fs: 1000.0, hop: 4 };
        let tone = Tone::from_parts(tb, 0, 100, 440.0, 1.0, None, None, None).expect("tone");

        // In sustain phase: gain should be 1.0
        let g = tone.gain_at(50);
        assert!((g - 1.0).abs() < 1e-6, "sustain without adsr: {g}");
    }

    #[test]
    fn render_steady_slice_matches_render_tick_bits_and_state() {
        use std::sync::Arc;
        let tb = Timebase {
            fs: 48_000.0,
            hop: 512,
        };
        let dt = 1.0 / tb.fs;
        let mut rhythms = Vec::with_capacity(512);
        let mut r = MeterState::default();
        for _ in 0..512 {
            rhythms.push(r);
            r.advance_in_place(dt);
        }

        let cases: Vec<(
            &str,
            BodyKind,
            Option<usize>,
            f32,
            f32,
            f32,
            Option<RenderModulatorSpec>,
        )> = vec![
            (
                "sine_unmod_boost",
                BodyKind::Sine,
                None,
                0.0,
                0.25,
                0.0,
                None,
            ),
            (
                "sine_sway",
                BodyKind::Sine,
                None,
                0.0,
                0.0, // signed-zero amp=0 with negative carrier
                0.0,
                Some(RenderModulatorSpec::DroneSway {
                    phase: 0.7,
                    sway_rate: 0.35,
                }),
            ),
            ("harm_1", BodyKind::Harmonic, Some(1), 5.0, 0.2, 0.0, None),
            ("harm_2", BodyKind::Harmonic, Some(2), 5.0, 0.2, 0.0, None),
            ("harm_4", BodyKind::Harmonic, Some(4), 5.0, 0.2, 0.0, None),
            (
                "harm_6_colony_sway",
                BodyKind::Harmonic,
                Some(6),
                10.0,
                0.035,
                0.0,
                Some(RenderModulatorSpec::DroneSway {
                    phase: 1.2,
                    sway_rate: 0.22,
                }),
            ),
            (
                "harm_6_motion_2c_sway",
                BodyKind::Harmonic,
                Some(6),
                0.0,
                0.046,
                2.0,
                Some(RenderModulatorSpec::DroneSway {
                    phase: 0.9,
                    sway_rate: 0.05,
                }),
            ),
            (
                "harm_8_motion_24c5",
                BodyKind::Harmonic,
                Some(8),
                1.0,
                0.15,
                24.5,
                None,
            ),
            ("harm_8", BodyKind::Harmonic, Some(8), 4.0, 0.15, 0.0, None),
            (
                "harm_12",
                BodyKind::Harmonic,
                Some(12),
                2.0,
                0.12,
                0.0,
                None,
            ),
        ];

        for (label, kind, modes, cont_drive, amp_val, motion, modulator) in cases {
            let snapshot = BodySnapshot {
                kind,
                attack_noise: 0.0,
                amp_scale: 1.0,
                brightness: 0.35,
                inharmonic: 0.0,
                spread: 0.0,
                unison: 1,
                motion,
                ratios: modes.map(|n| Arc::from((1..=n).map(|k| k as f32).collect::<Vec<_>>())),
            };
            let adsr = Some(ToneAdsr {
                attack_sec: 0.002,
                decay_sec: 0.004,
                sustain_level: 0.6,
                release_sec: 0.003,
            });
            // Short hold so the 512-sample steady slice crosses active -> release -> inactive (gain == 0).
            let mut actual = Tone::from_parts(
                tb,
                0,
                220,
                237.0,
                amp_val.max(0.05),
                Some(snapshot),
                modulator,
                adsr,
            )
            .expect("tone");
            if motion > 0.0 {
                // Non-64-aligned birth exercises the three-grid split (p, norm, age).
                actual.set_motion_clock(crate::life::sound::pitch_motion::MotionClock {
                    birth: 29,
                    seed: 0xFACE_B00C,
                });
            }
            actual.set_continuous_drive(cont_drive);
            actual.trigger_impulse(1.0);
            // Warm up 10 samples to start tone, settle pitch, and exercise offset counters.
            for t in 0..10u64 {
                actual.render_tick(t, tb.fs, dt, &rhythms[t as usize]);
            }
            if amp_val == 0.0 {
                actual.current_amp = 0.0;
                actual.target_amp = 0.0;
            }
            let mut expected = actual.clone();

            // Exercise steady slice across 450 samples (spanning active, release, and inactive ticks).
            let start = 10u64;
            let len = 450usize;
            let mut out_a = vec![0.0f32; len];
            let mut out_e = vec![0.0f32; len];
            assert!(
                actual.render_steady_slice(start, dt, &rhythms[10..10 + len], &mut out_a),
                "{label}: expected steady slice fast path"
            );
            for k in 0..len {
                out_e[k] = expected.render_tick(start + k as u64, tb.fs, dt, &rhythms[10 + k]);
            }
            assert_eq!(
                out_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                out_e.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label}: steady slice output bits"
            );
            assert_eq!(
                actual.radiated_amplitude.to_bits(),
                expected.radiated_amplitude.to_bits(),
                "{label}: radiated_amplitude"
            );
            assert_eq!(
                actual.sine_impulse_boost.to_bits(),
                expected.sine_impulse_boost.to_bits(),
                "{label}: sine_impulse_boost"
            );

            // Follow with ordinary render_tick calls to confirm identical post-slice state.
            for k in 0..32usize {
                let tick = start + len as u64 + k as u64;
                let sa = actual.render_tick(tick, tb.fs, dt, &rhythms[10 + len + k]);
                let se = expected.render_tick(tick, tb.fs, dt, &rhythms[10 + len + k]);
                assert_eq!(sa.to_bits(), se.to_bits(), "{label}: follow-up {k}");
            }
            assert_eq!(
                actual.radiated_amplitude.to_bits(),
                expected.radiated_amplitude.to_bits(),
                "{label}: follow-up radiated_amplitude"
            );
        }

        // Also verify pre-decay radiated_amplitude on an active Sine sample with nonzero boost.
        let sine_snap = BodySnapshot {
            kind: BodyKind::Sine,
            attack_noise: 0.0,
            amp_scale: 1.0,
            brightness: 0.0,
            inharmonic: 0.0,
            spread: 0.0,
            unison: 1,
            motion: 0.0,
            ratios: None,
        };
        let mut sa =
            Tone::from_parts(tb, 0, 2000, 440.0, 0.3, Some(sine_snap), None, None).expect("sine");
        sa.trigger_impulse(1.0);
        sa.render_tick(0, tb.fs, dt, &rhythms[0]);
        assert!(sa.sine_impulse_boost > 0.0);
        let mut se = sa.clone();
        let mut buf_a = [0.0f32; 70];
        let mut buf_e = [0.0f32; 70];
        assert!(sa.render_steady_slice(1, dt, &rhythms[1..71], &mut buf_a));
        for k in 0..70 {
            buf_e[k] = se.render_tick(1 + k as u64, tb.fs, dt, &rhythms[1 + k]);
        }
        assert_eq!(
            buf_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            buf_e.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            sa.radiated_amplitude.to_bits(),
            se.radiated_amplitude.to_bits()
        );
        assert_eq!(
            sa.sine_impulse_boost.to_bits(),
            se.sine_impulse_boost.to_bits()
        );
    }

    #[test]
    fn render_steady_slice_attack_cleanup_and_spectral_projection() {
        use crate::core::log2space::Log2Space;
        use std::sync::Arc;
        let tb = Timebase {
            fs: 48_000.0,
            hop: 512,
        };
        let dt = 1.0 / tb.fs;
        let rhythms = vec![MeterState::default(); 512];
        let snapshot = BodySnapshot {
            kind: BodyKind::Harmonic,
            attack_noise: 0.25,
            amp_scale: 1.0,
            brightness: 0.2,
            inharmonic: 0.0,
            spread: 0.0,
            unison: 1,
            motion: 0.0,
            ratios: Some(Arc::from(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
        };
        let mut actual =
            Tone::from_parts(tb, 0, 48_000, 220.0, 0.2, Some(snapshot), None, None).expect("tone");
        actual.trigger_impulse(1.0);
        let mut expected = actual.clone();

        // Advance until the attack burst has emitted its last sounding sample (remaining == 0, burst still Some).
        let mut tick = 0u64;
        loop {
            let sa = actual.render_tick(tick, tb.fs, dt, &rhythms[0]);
            let se = expected.render_tick(tick, tb.fs, dt, &rhythms[0]);
            assert_eq!(sa.to_bits(), se.to_bits());
            tick += 1;
            let AnyBackend::Oscillator(bank) = &actual.backend else {
                unreachable!();
            };
            // On the sample right after the final sounding sample, burst is STILL Some until cleanup.
            if bank.attack_idle() {
                break;
            }
            // While burst is present (including the silent cleanup sample), fast path MUST refuse.
            let mut probe = [0.0f32; 8];
            assert!(
                !actual.render_steady_slice(tick, dt, &rhythms[..8], &mut probe),
                "fast path must refuse while attack burst is active or pending cleanup at tick={tick}"
            );
            assert!(
                tick < 20_000,
                "attack burst should finish well within 20k samples"
            );
        }

        // Now burst is cleared: fast path must engage and match render_tick + project_spectral bit-for-bit.
        let mut out_a = [0.0f32; 128];
        let mut out_e = [0.0f32; 128];
        assert!(actual.render_steady_slice(tick, dt, &rhythms[..128], &mut out_a));
        for k in 0..128 {
            out_e[k] = expected.render_tick(tick + k as u64, tb.fs, dt, &rhythms[k]);
        }
        assert_eq!(
            out_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out_e.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        let space = Log2Space::new(55.0, 4_000.0, 24);
        let mut spec_a = vec![0.0f32; space.n_bins()];
        let mut spec_e = vec![0.0f32; space.n_bins()];
        let sig = ArticulationSignal {
            amplitude: 1.0,
            strike_gain: 1.0,
            is_active: true,
            relaxation: 0.0,
            tension: 0.0,
        };
        if let (AnyBackend::Oscillator(ba), AnyBackend::Oscillator(be)) =
            (&mut actual.backend, &mut expected.backend)
        {
            ba.project_spectral(&mut spec_a, &space, &sig);
            be.project_spectral(&mut spec_e, &space, &sig);
        }
        assert_eq!(
            spec_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            spec_e.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn render_steady_slice_refuses_non_steady_and_preserves_state() {
        use std::sync::Arc;
        let tb = Timebase {
            fs: 48_000.0,
            hop: 512,
        };
        let dt = 1.0 / tb.fs;
        let rhythms = vec![MeterState::default(); 32];
        let make_started = |motion: f32| {
            let snap = BodySnapshot {
                kind: BodyKind::Harmonic,
                attack_noise: 0.0,
                amp_scale: 1.0,
                brightness: 0.2,
                inharmonic: 0.0,
                spread: 0.0,
                unison: 1,
                motion,
                ratios: Some(Arc::from(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
            };
            let mut tone =
                Tone::from_parts(tb, 0, 4000, 220.0, 0.2, Some(snap), None, None).expect("tone");
            tone.trigger_impulse(1.0);
            tone.render_tick(0, tb.fs, dt, &rhythms[0]);
            tone
        };

        // 1. out.len() <= 1
        let mut t = make_started(0.0);
        let mut one = [0.0f32; 1];
        assert!(!t.render_steady_slice(1, dt, &rhythms[..1], &mut one));

        // 2. unstarted
        let mut t = Tone::from_parts(tb, 0, 4000, 220.0, 0.2, None, None, None).unwrap();
        let mut buf = [0.0f32; 16];
        assert!(!t.render_steady_slice(0, dt, &rhythms[..16], &mut buf));

        // 3. pending_trigger
        let mut t = make_started(0.0);
        t.arm_onset_trigger(0.5);
        assert!(!t.render_steady_slice(1, dt, &rhythms[..16], &mut buf));

        // 4. pending_impulse_energy
        let mut t = make_started(0.0);
        t.trigger_impulse(0.5);
        assert!(!t.render_steady_slice(1, dt, &rhythms[..16], &mut buf));

        // 5. pending_updates
        let mut t = make_started(0.0);
        assert!(t.schedule_update(
            5,
            ToneUpdate {
                target_amp: Some(0.1),
                ..Default::default()
            }
        ));
        assert!(!t.render_steady_slice(1, dt, &rhythms[..16], &mut buf));

        // 6. gliding pitch
        let mut t = make_started(0.0);
        t.set_smoothing_tau_sec(0.05);
        t.apply_update(&ToneUpdate {
            target_freq_hz: Some(330.0),
            ..Default::default()
        });
        assert!(!t.render_steady_slice(1, dt, &rhythms[..16], &mut buf));

        // 7. moving harmonic bank now uses steady slice with exact bit & state match
        let mut t_move = make_started(2.0);
        t_move.set_motion_clock(crate::life::sound::pitch_motion::MotionClock {
            birth: 19,
            seed: 0x51A7_C0DE,
        });
        let mut t_move_ref = t_move.clone();
        let mut move_slice = [0.0f32; 200];
        let mut move_ref = [0.0f32; 200];
        let long_rhythms = vec![MeterState::default(); 220];
        assert!(t_move.render_steady_slice(1, dt, &long_rhythms[..200], &mut move_slice));
        for k in 0..200 {
            move_ref[k] = t_move_ref.render_tick(1 + k as u64, tb.fs, dt, &long_rhythms[k]);
        }
        assert_eq!(
            move_slice.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            move_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        if let (AnyBackend::Oscillator(a), AnyBackend::Oscillator(b)) =
            (&t_move.backend, &t_move_ref.backend)
        {
            a.assert_render_state_bits(b);
        }

        // 8. Resonator backend
        let modal_snap = BodySnapshot {
            kind: BodyKind::Modal,
            attack_noise: 0.0,
            amp_scale: 1.0,
            brightness: 0.2,
            inharmonic: 0.0,
            spread: 0.0,
            unison: 1,
            motion: 0.0,
            ratios: Some(Arc::from(vec![1.0, 2.0, 3.0])),
        };
        let mut t =
            Tone::from_parts(tb, 0, 4000, 220.0, 0.2, Some(modal_snap), None, None).expect("modal");
        t.trigger_impulse(1.0);
        t.render_tick(0, tb.fs, dt, &rhythms[0]);
        assert!(!t.render_steady_slice(1, dt, &rhythms[..16], &mut buf));

        // 9. prototype enabled (research feature)
        #[cfg(feature = "research")]
        {
            let mut t = make_started(0.0);
            t.enable_phase3();
            assert!(!t.render_steady_slice(1, dt, &rhythms[..16], &mut buf));
        }
    }
}
