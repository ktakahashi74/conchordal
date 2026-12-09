#[cfg(feature = "research")]
#[path = "oscillator_bank/body_probe.rs"]
mod body_probe;

#[cfg(feature = "research")]
#[path = "oscillator_bank/prototype.rs"]
mod prototype;

use super::pitch_motion::{MotionClock, PERIOD};
use crate::core::float::splitmix64_next;
use crate::core::log2space::Log2Space;
use crate::core::mode_pattern::DEFAULT_MODE_COUNT;
use crate::life::sound::control::ToneControlBlock;
use crate::life::sound::mode_utils::{
    active_cluster_unison, cluster_detune_mul, cluster_spread_cents_from_public, cluster_weights,
};
use crate::life::sound::spectral::{
    add_log2_energy, harmonic_gain, harmonic_ratio, spectral_slope_from_brightness,
};
use crate::life::sound::{BodyKind, BodySnapshot};
use crate::life::voice::ArticulationSignal;
use crate::scenario::control::sanitize_motion_cents;
use crate::scenario::{HarmonicMode, TimbreGenotype};
use crate::synth::SynthError;
use fearless_simd::{Level, Simd, dispatch, f32x4, f32x8, prelude::*};
use std::f32::consts::TAU;
use std::sync::Arc;

pub(super) const PITCH_REFRESH_PERIOD_SAMPLES: usize = 64;

// Slow spectral-energy envelope for state->timbre coupling (TimbreGenotype.damping).
// Instant attack tracks the drive; slow release lets a ringing note darken toward
// a floor instead of freezing its attack brightness.
const SPECTRAL_ENV_RELEASE_SEC: f32 = 0.5;
// Undriven-but-ringing floor: sustained notes darken but stay audible (energy never 0).
const SPECTRAL_ENERGY_FLOOR: f32 = 0.3;
// Below this damping the coupling is inert; skip the machinery entirely.
const DAMPING_EPSILON: f32 = 1.0e-4;

#[derive(Debug, Clone)]
enum OscillatorProfile {
    Sine,
    Harmonic { genotype: TimbreGenotype },
}

#[derive(Debug, Clone)]
struct AttackState {
    amount: f32,
    noise: super::attack_noise::NoiseRender,
    seed: u64,
}

#[derive(Debug, Clone)]
pub struct OscillatorBank {
    #[cfg(test)]
    render_cost_oracle: bool,
    fs: f32,
    profile: OscillatorProfile,
    freq_mul: Vec<f32>,
    base_gain: Vec<f32>,
    attack: Option<Box<AttackState>>,
    damp_exp: Vec<f32>,
    x: Vec<f32>,
    y: Vec<f32>,
    rot_c: Vec<f32>,
    rot_s: Vec<f32>,
    gain_mask: Vec<f32>,
    lane_len_real: usize,
    lane_len_simd: usize,
    active_lane_len: usize,
    last_modes_len: usize,
    last_built_pitch_hz: f32,
    pending_phase_seed: Option<u64>,
    clock: MotionClock,
    motion_tick: u64,
    motion_block: Option<u64>,
    moving: bool,
    drive_env: f32,
    drive_decay: f32,
    spectral_env: f32,
    spectral_env_decay: f32,
    spectral_damping_active: bool,
    pitch_counter: usize,
    norm_counter: usize,
    #[cfg(test)]
    rebuild_count: usize,
    #[cfg(test)]
    motion_refresh_count: usize,
}

impl OscillatorBank {
    pub fn from_snapshot(fs: f32, snapshot: &BodySnapshot) -> Result<Self, SynthError> {
        if !fs.is_finite() || fs <= 0.0 {
            return Err(SynthError::InvalidSampleRate);
        }

        let (profile, freq_mul, base_gain, damp_exp, lane_len_real) = match snapshot.kind {
            BodyKind::Sine => {
                let (freq_mul, base_gain, lane_len_real) = build_sine_lanes();
                let damp_exp = vec![0.0; lane_len_real];
                (
                    OscillatorProfile::Sine,
                    freq_mul,
                    base_gain,
                    damp_exp,
                    lane_len_real,
                )
            }
            BodyKind::Harmonic => {
                let genotype = TimbreGenotype {
                    mode: HarmonicMode::Harmonic,
                    stiffness: snapshot.inharmonic.clamp(0.0, 1.0),
                    spectral_slope: spectral_slope_from_brightness(snapshot.brightness),
                    comb: 0.0,
                    damping: 0.5,
                    jitter: sanitize_motion_cents(snapshot.motion),
                };
                let partials = snapshot
                    .ratios
                    .as_deref()
                    .map_or(DEFAULT_MODE_COUNT, |ratios| ratios.len())
                    .max(1);
                let cluster_spread_cents = cluster_spread_cents_from_public(snapshot.spread);
                let (freq_mul, base_gain, damp_exp, lane_len_real) = build_harmonic_lanes(
                    partials,
                    cluster_spread_cents,
                    snapshot.unison,
                    &genotype,
                    snapshot.ratios.as_ref(),
                );
                (
                    OscillatorProfile::Harmonic { genotype },
                    freq_mul,
                    base_gain,
                    damp_exp,
                    lane_len_real,
                )
            }
            BodyKind::Modal => {
                debug_assert!(
                    !matches!(snapshot.kind, BodyKind::Modal),
                    "modal snapshots must not be routed to OscillatorBank"
                );
                let (freq_mul, base_gain, lane_len_real) = build_sine_lanes();
                let damp_exp = vec![0.0; lane_len_real];
                (
                    OscillatorProfile::Sine,
                    freq_mul,
                    base_gain,
                    damp_exp,
                    lane_len_real,
                )
            }
        };

        let spectral_damping_active = match &profile {
            OscillatorProfile::Harmonic { genotype } => genotype.damping > DAMPING_EPSILON,
            OscillatorProfile::Sine => false,
        };

        let lane_len_simd = round_up_to_8(lane_len_real.max(1));
        let mut freq_mul_padded = vec![0.0; lane_len_simd];
        let mut base_gain_padded = vec![0.0; lane_len_simd];
        let mut damp_exp_padded = vec![0.0; lane_len_simd];
        freq_mul_padded[..lane_len_real].copy_from_slice(&freq_mul);
        base_gain_padded[..lane_len_real].copy_from_slice(&base_gain);
        damp_exp_padded[..lane_len_real].copy_from_slice(&damp_exp);

        Ok(Self {
            #[cfg(test)]
            render_cost_oracle: false,
            fs,
            profile,
            freq_mul: freq_mul_padded,
            attack: (snapshot.kind == BodyKind::Harmonic && snapshot.attack_noise > 0.).then(
                || {
                    Box::new(AttackState {
                        amount: snapshot.attack_noise,
                        noise: Default::default(),
                        seed: 0,
                    })
                },
            ),
            base_gain: base_gain_padded,
            damp_exp: damp_exp_padded,
            x: padded_unit_x(lane_len_simd),
            y: vec![0.0; lane_len_simd],
            rot_c: padded_unit_x(lane_len_simd),
            rot_s: vec![0.0; lane_len_simd],
            gain_mask: vec![0.0; lane_len_simd],
            lane_len_real,
            lane_len_simd,
            active_lane_len: 0,
            last_modes_len: 0,
            last_built_pitch_hz: 0.0,
            pending_phase_seed: None,
            clock: MotionClock::default(),
            motion_tick: 0,
            motion_block: None,
            moving: snapshot.kind == BodyKind::Harmonic
                && sanitize_motion_cents(snapshot.motion) > 0.,
            drive_env: 0.0,
            drive_decay: (-1.0 / (0.08 * fs)).exp(),
            spectral_env: 0.0,
            spectral_env_decay: (-1.0 / (SPECTRAL_ENV_RELEASE_SEC * fs)).exp(),
            spectral_damping_active,
            pitch_counter: 0,
            norm_counter: 0,
            #[cfg(test)]
            rebuild_count: 0,
            #[cfg(test)]
            motion_refresh_count: 0,
        })
    }

    pub fn is_sine(&self) -> bool {
        matches!(self.profile, OscillatorProfile::Sine)
    }

    pub(crate) fn reset_state(&mut self, snapshot: &BodySnapshot) {
        #[cfg(test)]
        {
            self.render_cost_oracle = false;
            self.rebuild_count = 0;
            self.motion_refresh_count = 0;
        }
        if let OscillatorProfile::Harmonic { genotype } = &mut self.profile {
            genotype.jitter = sanitize_motion_cents(snapshot.motion);
        }
        if let Some(attack) = self.attack.as_mut() {
            attack.amount = snapshot.attack_noise;
            attack.noise = Default::default();
            attack.seed = 0;
        }
        self.x.fill(1.0);
        self.y.fill(0.0);
        self.rot_c.fill(1.0);
        self.rot_s.fill(0.0);
        self.gain_mask.fill(0.0);
        self.active_lane_len = 0;
        self.last_modes_len = 0;
        self.last_built_pitch_hz = 0.0;
        self.pending_phase_seed = None;
        self.clock = MotionClock::default();
        self.motion_tick = 0;
        self.motion_block = None;
        self.moving =
            snapshot.kind == BodyKind::Harmonic && sanitize_motion_cents(snapshot.motion) > 0.0;
        self.drive_env = 0.0;
        self.spectral_env = 0.0;
        self.pitch_counter = 0;
        self.norm_counter = 0;
    }

    #[cfg(any(test, feature = "research"))]
    pub(crate) fn sine_state(&self, pitch_hz: f32) -> Option<([f32; 2], [f32; 2])> {
        if !self.is_sine() || !pitch_hz.is_finite() || pitch_hz <= 0. {
            return None;
        }
        let pitch = pitch_hz.max(1.);
        if pitch > (self.fs * 0.49).max(1.) {
            return Some(([0.; 2], [1., 0.]));
        }
        let refresh = self.pitch_counter == 0 || self.needs_pitch_state_refresh(pitch);
        let state = if let Some(mut seed) = self.pending_phase_seed {
            if !refresh {
                return None;
            }
            seeded_phase_state(&mut seed)
        } else {
            [self.x[0], self.y[0]]
        };
        let rotation = if refresh {
            let phase = TAU * pitch / self.fs;
            [phase.cos(), phase.sin()]
        } else {
            [self.rot_c[0], self.rot_s[0]]
        };
        Some((state, rotation))
    }

    /// Read-only lanes of a static-pitch harmonic bank. `impulse` is the onset drive of a
    /// tone that has not rendered yet.
    #[cfg(any(test, feature = "research"))]
    pub(crate) fn bank_forecast(
        &self,
        pitch_hz: f32,
        first_sample: u64,
        impulse: Option<f32>,
    ) -> Option<super::bank_forecast::BankForecast> {
        #[cfg(any(test, feature = "research"))]
        use super::bank_forecast::{BankForecast, LANES, Lane, Response};
        let OscillatorProfile::Harmonic { genotype } = &self.profile else {
            return None;
        };
        if !pitch_hz.is_finite() {
            return None;
        }
        let pitch = pitch_hz.max(1.);
        let mut lanes = [Lane::default(); LANES];
        let len = if let Some(impulse) = impulse {
            let mut seed = self.pending_phase_seed;
            let max_freq_hz = (self.fs * 0.49).max(1.);
            let mut len = 0;
            for idx in 0..self.lane_len_real {
                let freq_hz = pitch * self.freq_mul[idx];
                let active = freq_hz.is_finite() && freq_hz > 0. && freq_hz <= max_freq_hz;
                // The renderer seeds culled lanes too, after the active prefix.
                if !active {
                    break;
                }
                let dphi = TAU * freq_hz / self.fs;
                *lanes.get_mut(idx)? = Lane {
                    state: seed
                        .as_mut()
                        .map_or([self.x[idx], self.y[idx]], seeded_phase_state),
                    step: if self.moving {
                        [pitch, self.freq_mul[idx]]
                    } else {
                        [dphi.cos(), dphi.sin()]
                    },
                    gain: self.base_gain[idx],
                    held: 0.,
                    damping: self.damp_exp[idx],
                };
                len = idx + 1;
            }
            if self.pitch_counter != 0 || !impulse.is_finite() {
                return None;
            }
            len
        } else {
            if self.pending_phase_seed.is_some() || self.needs_pitch_state_refresh(pitch) {
                return None;
            }
            for idx in 0..self.active_lane_len {
                *lanes.get_mut(idx)? = Lane {
                    state: [self.x[idx], self.y[idx]],
                    step: if self.moving {
                        [pitch, self.freq_mul[idx]]
                    } else {
                        [self.rot_c[idx], self.rot_s[idx]]
                    },
                    gain: self.base_gain[idx],
                    held: self.gain_mask[idx],
                    damping: self.damp_exp[idx],
                };
            }
            self.active_lane_len
        };
        let period = PITCH_REFRESH_PERIOD_SAMPLES;
        let damped = self.spectral_damping_active;
        Some(BankForecast {
            first_sample,
            burst: match impulse {
                Some(v) => self.burst(pitch, first_sample, v),
                None => self.sounding_burst(),
            },
            response: Response::Oscillator {
                motion: self
                    .moving
                    .then_some((self.clock, self.fs, genotype.jitter)),
                drive_env: impulse.map_or(self.drive_env * self.drive_decay, |v| v.clamp(0., 4.)),
                drive_decay: self.drive_decay,
                spectral_env: if !damped {
                    0.
                } else {
                    impulse.map_or(self.spectral_env * self.spectral_env_decay, |v| {
                        v.clamp(0., 1.)
                    })
                },
                spectral_decay: self.spectral_env_decay,
                // An inert coupling leaves every gain at its base value.
                spectral_floor: if damped { SPECTRAL_ENERGY_FLOOR } else { 1. },
                refresh_at: first_sample + ((period - self.pitch_counter) % period) as u64,
                refresh_period: period as u64,
            },
            len,
            lanes,
        })
    }

    pub fn seed_phases(&mut self, seed: u64) {
        if let Some(r) = self.attack.as_mut() {
            r.seed = seed;
        }
        self.pending_phase_seed = Some(seed);
        self.clock.seed = seed ^ 0xA5A5_5A5A_DEAD_BEEF;
    }

    pub fn last_modes_len(&self) -> usize {
        self.last_modes_len
    }

    fn apply_phase_seed_if_needed(&mut self) {
        let Some(mut state) = self.pending_phase_seed.take() else {
            return;
        };
        for idx in 0..self.lane_len_real {
            [self.x[idx], self.y[idx]] = seeded_phase_state(&mut state);
        }
    }

    fn active_ratios(&self, pitch: f32) -> &[f32] {
        let ratios = &self.freq_mul[..self.lane_len_real];
        let end = ratios.partition_point(|&r| pitch * r <= self.fs * 0.49);
        &ratios[..end]
    }

    pub(super) fn burst(
        &self,
        pitch: f32,
        tick: u64,
        impulse: f32,
    ) -> Option<super::attack_noise::Burst> {
        let r = self.attack.as_ref()?;
        let ratios = self.active_ratios(pitch);
        Some(super::attack_noise::Burst {
            onset: tick,
            seed: r.seed,
            fs: self.fs,
            low: pitch * ratios.first()?,
            high: pitch * ratios.last()?,
            rms: r.amount * impulse,
        })
    }

    pub(super) fn last_burst_end(&self) -> u64 {
        self.attack.as_ref().map_or(0, |r| r.noise.end_tick)
    }

    #[cfg(any(test, feature = "research"))]
    fn sounding_burst(&self) -> Option<super::attack_noise::Burst> {
        self.attack.as_ref()?.noise.burst
    }

    pub(crate) fn attack_idle(&self) -> bool {
        self.attack
            .as_ref()
            .is_none_or(|state| state.noise.is_idle())
    }

    pub(crate) fn attack_sample(
        &mut self,
        pitch: f32,
        tick: u64,
        impulse: f32,
        strike_gain: f32,
    ) -> f32 {
        if self.attack.is_none() {
            return 0.;
        }
        let burst = if impulse > 0. {
            self.burst(pitch, tick, impulse * strike_gain)
        } else {
            None
        };
        let noise = &mut self.attack.as_mut().unwrap().noise;
        if let Some(burst) = burst {
            noise.start(burst);
        }
        noise.sample()
    }

    fn refresh_pitch_state(&mut self, nominal_pitch_hz: f32) {
        #[cfg(test)]
        if self.render_cost_oracle {
            self.refresh_pitch_state_oracle(nominal_pitch_hz);
            return;
        }
        #[cfg(test)]
        {
            self.rebuild_count = self.rebuild_count.saturating_add(1);
        }

        if !nominal_pitch_hz.is_finite() || nominal_pitch_hz <= 0.0 {
            self.gain_mask.fill(0.0);
            self.active_lane_len = 0;
            self.last_modes_len = 0;
            self.last_built_pitch_hz = nominal_pitch_hz;
            return;
        }

        // Identical pitch has identical rotations; damping still resets its base gains.
        if nominal_pitch_hz.to_bits() == self.last_built_pitch_hz.to_bits() {
            self.gain_mask[..self.active_lane_len]
                .copy_from_slice(&self.base_gain[..self.active_lane_len]);
            self.apply_phase_seed_if_needed();
            return;
        }

        self.motion_block = None;
        let max_freq_hz = (self.fs * 0.49).max(1.0);

        self.active_lane_len = 0;
        self.last_modes_len = 0;
        let mut culled_from = self.lane_len_real;
        for idx in 0..self.lane_len_real {
            let freq_hz = nominal_pitch_hz * self.freq_mul[idx];
            let is_active = freq_hz.is_finite() && freq_hz > 0.0 && freq_hz <= max_freq_hz;
            if !is_active {
                culled_from = idx;
                break;
            }

            let dphi = TAU * freq_hz / self.fs;
            self.rot_c[idx] = dphi.cos();
            self.rot_s[idx] = dphi.sin();
            self.gain_mask[idx] = self.base_gain[idx];
            self.last_modes_len += 1;
            self.active_lane_len = idx + 1;
        }
        for idx in culled_from..self.lane_len_real {
            self.gain_mask[idx] = 0.0;
        }
        for idx in self.lane_len_real..self.lane_len_simd {
            self.rot_c[idx] = 1.0;
            self.rot_s[idx] = 0.0;
            self.gain_mask[idx] = 0.0;
        }

        self.apply_phase_seed_if_needed();
        // Newly unculled lanes must be corrected before they rotate again.
        if nominal_pitch_hz.to_bits() != self.last_built_pitch_hz.to_bits() {
            self.norm_counter = 0;
        }
        self.last_built_pitch_hz = nominal_pitch_hz;
    }

    pub(crate) fn set_motion_clock(&mut self, clock: MotionClock) {
        self.clock = clock;
        self.motion_block = None;
    }

    pub(crate) fn update_motion(&mut self, clock: Option<MotionClock>, amount: f32) {
        let OscillatorProfile::Harmonic { genotype } = &mut self.profile else {
            return;
        };
        let amount = sanitize_motion_cents(amount);
        genotype.jitter = amount;
        self.moving = amount > 0.;
        if let Some(clock) = clock {
            self.set_motion_clock(clock);
        }
        // Restore nominal rotations immediately when motion returns to zero.
        self.last_built_pitch_hz = f32::NAN;
    }

    pub(crate) fn at_tick(&mut self, tick: u64) {
        self.motion_tick = tick;
    }

    pub(super) fn refresh_motion_state(&mut self, pitch: f32, tick: u64) {
        let block = tick.saturating_sub(self.clock.birth) / PERIOD;
        if self.motion_block == Some(block) {
            return;
        }
        self.motion_block = Some(block);
        #[cfg(test)]
        {
            self.motion_refresh_count += 1;
        }
        let OscillatorProfile::Harmonic { genotype } = &self.profile else {
            return;
        };
        let offset = self.clock.offset(tick, self.fs, genotype.jitter);
        let base_angle = std::f64::consts::TAU * f64::from(pitch) / f64::from(self.fs)
            * (1. + f64::from(offset));
        for idx in 0..self.active_lane_len {
            let (sin, cos) = (base_angle * f64::from(self.freq_mul[idx])).sin_cos();
            self.rot_s[idx] = sin as f32;
            self.rot_c[idx] = cos as f32;
        }
    }

    fn needs_pitch_state_refresh(&self, nominal_pitch_hz: f32) -> bool {
        if !nominal_pitch_hz.is_finite() || !self.last_built_pitch_hz.is_finite() {
            return nominal_pitch_hz.to_bits() != self.last_built_pitch_hz.to_bits();
        }
        (nominal_pitch_hz - self.last_built_pitch_hz).abs() > 1.0e-6
    }

    pub(super) fn excitation_gain(&mut self, drive: f32) -> f32 {
        match &self.profile {
            OscillatorProfile::Sine => 1.0,
            OscillatorProfile::Harmonic { .. } => {
                let drive = drive.max(0.0);
                let env = (self.drive_env * self.drive_decay)
                    .max(drive)
                    .clamp(0.0, 4.0);
                // Below 1e-15, 0.25 * env is 8 orders below f32::EPSILON of 1.0 (0 ULP).
                self.drive_env = if env >= 1e-15 { env } else { 0.0 };
                1.0 + 0.25 * self.drive_env
            }
        }
    }

    // Track the slow spectral-energy envelope from the drive input: instant attack,
    // slow release. Cheap per-sample update; the powf recompute is periodic.
    fn advance_spectral_env(&mut self, drive: f32) {
        let drive = drive.clamp(0.0, 1.0);
        let env = (self.spectral_env * self.spectral_env_decay).max(drive);
        // Below 1e-15, (1 - SPECTRAL_ENERGY_FLOOR) * env is 0 ULP above the floor.
        self.spectral_env = if env >= 1e-15 { env } else { 0.0 };
    }

    // Effective excitation energy in [floor, 1]; the floor keeps a ringing note audible.
    fn spectral_energy(&self) -> f32 {
        (SPECTRAL_ENERGY_FLOOR + (1.0 - SPECTRAL_ENERGY_FLOOR) * self.spectral_env)
            .clamp(SPECTRAL_ENERGY_FLOOR, 1.0)
    }

    // Thin upper partials as energy decays: gain_mask = base_gain * energy^(damping*k).
    // Called only right after a pitch-state refresh (which resets gain_mask to base gains).
    fn apply_spectral_damping(&mut self) {
        let energy = self.spectral_energy();
        for idx in 0..self.active_lane_len {
            self.gain_mask[idx] = self.base_gain[idx] * energy.powf(self.damp_exp[idx]);
        }
    }

    // Use a render clock: phase3_carrier keeps rotating with closed control,
    // when pitch_counter is held. Culled lanes stay frozen until reactivation.
    fn advance_norm_correction(&mut self) {
        if self.norm_counter == 0 {
            for idx in 0..self.active_lane_len {
                let x = self.x[idx];
                let y = self.y[idx];
                let norm_sq = x * x + y * y;
                // Newton's inverse-square-root step leaves O((norm_sq - 1)^2).
                let gain = 1.5 - 0.5 * norm_sq;
                self.x[idx] = x * gain;
                self.y[idx] = y * gain;
            }
        }
        self.norm_counter = (self.norm_counter + 1) % PITCH_REFRESH_PERIOD_SAMPLES;
    }

    #[cfg(debug_assertions)]
    pub(super) fn debug_assert_state_norms_sane(&self) {
        for idx in 0..self.active_lane_len {
            let norm_sq = self.x[idx] * self.x[idx] + self.y[idx] * self.y[idx];
            debug_assert!(
                norm_sq.is_finite() && (0.25..=4.0).contains(&norm_sq),
                "oscillator lane {idx} magnitude drifted: |state|^2 = {norm_sq}"
            );
        }
    }

    /// Rotates every active lane once. Per-sample calls use the compile-time baseline
    /// level (SSE2, NEON), which needs no runtime dispatch. Without `mul_add`, every
    /// level matches `process_sample_basic` bit for bit.
    fn process_sample(&mut self) -> f32 {
        self.advance_norm_correction();
        dispatch!(Level::baseline(), simd => {
            self.process_sample_lanes(simd)
        })
    }

    #[inline(always)]
    fn process_sample_lanes<S: Simd>(&mut self, simd: S) -> f32 {
        let active = self.active_lane_len;
        let mut out = 0.0;
        let mut idx = 0;
        while idx + 8 <= active {
            let lanes = idx..idx + 8;
            let load = |values: &[f32]| f32x8::from_slice(simd, &values[lanes.clone()]);
            let (x0, y0, c, s) = (
                load(&self.x),
                load(&self.y),
                load(&self.rot_c),
                load(&self.rot_s),
            );
            let x1 = c * x0 - s * y0;
            let y1 = s * x0 + c * y0;
            x1.store_slice(&mut self.x[lanes.clone()]);
            y1.store_slice(&mut self.y[lanes.clone()]);
            for (gain, y1) in self.gain_mask[lanes].iter().zip(y1.to_array()) {
                out += gain * y1;
            }
            idx += 8;
        }
        let rem = active - idx;
        if rem >= 5 {
            debug_assert!(idx + 8 <= self.lane_len_simd);
            let padded = idx..idx + 8;
            let load = |values: &[f32]| f32x8::from_slice(simd, &values[padded.clone()]);
            let (x0, y0, c, s) = (
                load(&self.x),
                load(&self.y),
                load(&self.rot_c),
                load(&self.rot_s),
            );
            let x1 = (c * x0 - s * y0).to_array();
            let y1 = (s * x0 + c * y0).to_array();
            self.x[idx..active].copy_from_slice(&x1[..rem]);
            self.y[idx..active].copy_from_slice(&y1[..rem]);
            for k in 0..rem {
                out += self.gain_mask[idx + k] * y1[k];
            }
        } else if rem >= 2 {
            debug_assert!(idx + 4 <= self.lane_len_simd);
            let padded = idx..idx + 4;
            let load = |values: &[f32]| f32x4::from_slice(simd, &values[padded.clone()]);
            let (x0, y0, c, s) = (
                load(&self.x),
                load(&self.y),
                load(&self.rot_c),
                load(&self.rot_s),
            );
            let x1 = (c * x0 - s * y0).to_array();
            let y1 = (s * x0 + c * y0).to_array();
            self.x[idx..active].copy_from_slice(&x1[..rem]);
            self.y[idx..active].copy_from_slice(&y1[..rem]);
            for k in 0..rem {
                out += self.gain_mask[idx + k] * y1[k];
            }
        } else if rem == 1 {
            let (x0, y0) = (self.x[idx], self.y[idx]);
            let (c, s) = (self.rot_c[idx], self.rot_s[idx]);
            let x1 = c * x0 - s * y0;
            let y1 = s * x0 + c * y0;
            self.x[idx] = x1;
            self.y[idx] = y1;
            out += self.gain_mask[idx] * y1;
        }
        out
    }

    /// Rotates active lanes across a constant-rotation segment in registers, accumulating
    /// individual weighted lanes in ascending order to match `process_sample_basic` bit for bit.
    /// Caller must zero-initialize `out` and perform sample-0 refresh/norm beforehand.
    pub(crate) fn render_segment_unit_carrier(&mut self, out: &mut [f32]) {
        if self.active_lane_len == 0 || out.is_empty() {
            return;
        }
        dispatch!(Level::baseline(), simd => {
            self.render_segment_lanes(simd, out);
        });
    }

    #[inline(always)]
    fn render_segment_lanes<S: Simd>(&mut self, simd: S, out: &mut [f32]) {
        let active = self.active_lane_len;
        let mut base = 0;
        while base + 8 <= active {
            let lanes = base..base + 8;
            let load = |values: &[f32]| f32x8::from_slice(simd, &values[lanes.clone()]);
            let (mut x, mut y) = (load(&self.x), load(&self.y));
            let (c, s, gain) = (load(&self.rot_c), load(&self.rot_s), load(&self.gain_mask));
            for sample in out.iter_mut() {
                let x1 = c * x - s * y;
                let y1 = s * x + c * y;
                x = x1;
                y = y1;
                let weighted = (gain * y1).to_array();
                for w in weighted {
                    *sample += w;
                }
            }
            x.store_slice(&mut self.x[lanes.clone()]);
            y.store_slice(&mut self.y[lanes]);
            base += 8;
        }
        let rem = active - base;
        if rem >= 5 {
            debug_assert!(base + 8 <= self.lane_len_simd);
            let padded = base..base + 8;
            let load = |values: &[f32]| f32x8::from_slice(simd, &values[padded.clone()]);
            let (mut x, mut y) = (load(&self.x), load(&self.y));
            let (c, s, gain) = (load(&self.rot_c), load(&self.rot_s), load(&self.gain_mask));
            for sample in out.iter_mut() {
                let x1 = c * x - s * y;
                let y1 = s * x + c * y;
                x = x1;
                y = y1;
                let weighted = (gain * y1).to_array();
                for &w in &weighted[..rem] {
                    *sample += w;
                }
            }
            self.x[base..active].copy_from_slice(&x.to_array()[..rem]);
            self.y[base..active].copy_from_slice(&y.to_array()[..rem]);
        } else if rem >= 2 {
            debug_assert!(base + 4 <= self.lane_len_simd);
            let padded = base..base + 4;
            let load = |values: &[f32]| f32x4::from_slice(simd, &values[padded.clone()]);
            let (mut x, mut y) = (load(&self.x), load(&self.y));
            let (c, s, gain) = (load(&self.rot_c), load(&self.rot_s), load(&self.gain_mask));
            for sample in out.iter_mut() {
                let x1 = c * x - s * y;
                let y1 = s * x + c * y;
                x = x1;
                y = y1;
                let weighted = (gain * y1).to_array();
                for &w in &weighted[..rem] {
                    *sample += w;
                }
            }
            self.x[base..active].copy_from_slice(&x.to_array()[..rem]);
            self.y[base..active].copy_from_slice(&y.to_array()[..rem]);
        } else if rem == 1 {
            let (mut x, mut y) = (self.x[base], self.y[base]);
            let (c, s, gain) = (self.rot_c[base], self.rot_s[base], self.gain_mask[base]);
            for sample in out.iter_mut() {
                let x1 = c * x - s * y;
                let y1 = s * x + c * y;
                x = x1;
                y = y1;
                *sample += gain * y1;
            }
            self.x[base] = x;
            self.y[base] = y;
        }
    }

    pub(crate) fn begin_constant_pitch_segment(
        &mut self,
        nominal_pitch_hz: f32,
        drive0: f32,
        tick0: u64,
        remaining: usize,
    ) -> (usize, usize, usize) {
        let p = self.pitch_counter;
        let refreshed = p == 0 || self.needs_pitch_state_refresh(nominal_pitch_hz);
        if refreshed {
            self.refresh_pitch_state(nominal_pitch_hz);
        }
        if self.moving {
            self.refresh_motion_state(nominal_pitch_hz, tick0);
        }
        if self.spectral_damping_active {
            self.advance_spectral_env(drive0);
            if refreshed {
                self.apply_spectral_damping();
            }
        }
        self.advance_norm_correction();
        let n = self.norm_counter;
        let mut extra = (remaining - 1)
            .min(PITCH_REFRESH_PERIOD_SAMPLES - 1 - p)
            .min((PITCH_REFRESH_PERIOD_SAMPLES - n) % PITCH_REFRESH_PERIOD_SAMPLES);
        if self.moving {
            // Keep rotations constant within one 64-sample age-grid block.
            let age_rem = if tick0 >= self.clock.birth {
                (PERIOD - 1 - ((tick0 - self.clock.birth) % PERIOD)) as usize
            } else {
                (self.clock.birth - tick0)
                    .saturating_add(PERIOD - 1)
                    .min(usize::MAX as u64) as usize
            };
            extra = extra.min(age_rem);
        }
        (p, n, 1 + extra)
    }

    pub(crate) fn finish_constant_pitch_segment(&mut self, p: usize, n: usize, len: usize) {
        self.pitch_counter = (p + len) % PITCH_REFRESH_PERIOD_SAMPLES;
        self.norm_counter = (n + len - 1) % PITCH_REFRESH_PERIOD_SAMPLES;
    }

    pub(crate) fn advance_spectral_env_sample(&mut self, drive: f32) {
        if self.spectral_damping_active {
            self.advance_spectral_env(drive);
        }
    }

    pub fn render_block(&mut self, drive: &[f32], ctrl: ToneControlBlock, out: &mut [f32]) {
        if out.is_empty() {
            return;
        }

        if out.len() > 1
            && ctrl.pitch_hz.step == 0.0
            && ctrl.pitch_hz.start.is_finite()
            && !self.moving
        {
            let nominal_pitch_hz = ctrl.pitch_hz.start.max(1.0);
            let mut carrier = [0.0f32; PITCH_REFRESH_PERIOD_SAMPLES];
            let mut pos = 0;
            while pos < out.len() {
                let drive0 = drive.get(pos).copied().unwrap_or(0.0);
                let tick0 = self.motion_tick.saturating_add(pos as u64);
                let (p, n, len) = self.begin_constant_pitch_segment(
                    nominal_pitch_hz,
                    drive0,
                    tick0,
                    out.len() - pos,
                );
                if self.spectral_damping_active {
                    for k in 1..len {
                        let d = drive.get(pos + k).copied().unwrap_or(0.0);
                        self.advance_spectral_env(d);
                    }
                }
                carrier[..len].fill(0.0);
                self.render_segment_unit_carrier(&mut carrier[..len]);
                for (k, &sample) in carrier[..len].iter().enumerate() {
                    let idx = pos + k;
                    let amp = ctrl.amp.start + ctrl.amp.step * idx as f32;
                    let drive_sample = drive.get(idx).copied().unwrap_or(0.0);
                    if amp.is_finite() {
                        let drive_gain = self.excitation_gain(drive_sample);
                        out[idx] += amp.max(0.0) * drive_gain * sample;
                    }
                }
                self.finish_constant_pitch_segment(p, n, len);
                pos += len;
            }
            self.motion_tick = self.motion_tick.saturating_add(out.len() as u64);
            #[cfg(debug_assertions)]
            self.debug_assert_state_norms_sane();
            return;
        }

        for (idx, y) in out.iter_mut().enumerate() {
            let tick = self.motion_tick;
            self.motion_tick = tick.saturating_add(1);
            let pitch_hz = ctrl.pitch_hz.start + ctrl.pitch_hz.step * idx as f32;
            let nominal_pitch_hz = if pitch_hz.is_finite() {
                pitch_hz.max(1.0)
            } else {
                pitch_hz
            };
            let amp = ctrl.amp.start + ctrl.amp.step * idx as f32;
            let drive_sample = drive.get(idx).copied().unwrap_or(0.0);
            let refreshed =
                self.pitch_counter == 0 || self.needs_pitch_state_refresh(nominal_pitch_hz);
            if refreshed {
                self.refresh_pitch_state(nominal_pitch_hz);
            }
            if self.moving {
                self.refresh_motion_state(nominal_pitch_hz, tick);
            }
            if self.spectral_damping_active {
                self.advance_spectral_env(drive_sample);
                // Recompute the powf gains only on the pitch cadence (every 64 samples)
                // and after each pitch refresh, never per sample.
                if refreshed {
                    self.apply_spectral_damping();
                }
            }

            let sample = self.process_sample();
            if amp.is_finite() {
                let drive_gain = self.excitation_gain(drive_sample);
                *y += amp.max(0.0) * drive_gain * sample;
            }

            self.pitch_counter = (self.pitch_counter + 1) % PITCH_REFRESH_PERIOD_SAMPLES;
        }

        #[cfg(debug_assertions)]
        self.debug_assert_state_norms_sane();
    }

    pub fn project_spectral(
        &mut self,
        amps: &mut [f32],
        space: &Log2Space,
        signal: &ArticulationSignal,
    ) {
        debug_assert_eq!(amps.len(), space.n_bins());
        if let Some(r) = &self.attack {
            r.noise.project(amps, space);
        }
        if !signal.is_active || signal.amplitude <= 0.0 {
            return;
        }
        let pitch_hz = self.last_built_pitch_hz;
        if !pitch_hz.is_finite() || pitch_hz <= 0.0 {
            return;
        }
        let amp_scale = signal.amplitude;
        if amp_scale <= 0.0 {
            return;
        }

        // Use gain_mask so the predictive projection matches the effective (damped)
        // gains the ecology actually hears. gain_mask zeros Nyquist-culled lanes.
        let max_freq_hz = (self.fs * 0.49).max(1.0);
        for idx in 0..self.lane_len_real {
            let freq_hz = pitch_hz * self.freq_mul[idx];
            if !freq_hz.is_finite() || freq_hz <= 0.0 || freq_hz > max_freq_hz {
                continue;
            }
            add_log2_energy(amps, space, freq_hz, amp_scale * self.gain_mask[idx]);
        }
    }
}

fn build_sine_lanes() -> (Vec<f32>, Vec<f32>, usize) {
    (vec![1.0], vec![1.0], 1)
}

fn build_harmonic_lanes(
    partials: usize,
    cluster_spread_cents: f32,
    cluster_unison: usize,
    genotype: &TimbreGenotype,
    ratios: Option<&Arc<[f32]>>,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, usize) {
    let cluster_unison = active_cluster_unison(cluster_spread_cents, cluster_unison);
    let lane_len_real = partials.max(1) * cluster_unison.max(1);
    let mut lanes = Vec::with_capacity(lane_len_real);
    // Base gains stay damping-free (energy = 1); damping is applied dynamically on
    // top at render time via the per-lane exponent below.
    let energy = 1.0;
    let damping = genotype.damping.max(0.0);
    let weights = cluster_weights(cluster_spread_cents, cluster_unison);

    for partial_idx in 0..partials.max(1) {
        let k = partial_idx.saturating_add(1);
        let ratio = partial_ratio(ratios, genotype, partial_idx);
        let partial_gain = harmonic_gain(genotype, k, energy);
        // Per-partial damping exponent matches harmonic_gain: energy^(damping * k).
        let damp_exp = damping * k as f32;
        for unison_idx in 0..cluster_unison {
            let detune = cluster_detune_mul(cluster_spread_cents, cluster_unison, unison_idx);
            lanes.push((ratio * detune, partial_gain * weights[unison_idx], damp_exp));
        }
    }

    lanes.sort_by(|(lhs, ..), (rhs, ..)| lhs.total_cmp(rhs));
    let mut freq_mul = Vec::with_capacity(lane_len_real);
    let mut base_gain = Vec::with_capacity(lane_len_real);
    let mut damp_exp = Vec::with_capacity(lane_len_real);
    for (ratio, gain, exp) in lanes {
        freq_mul.push(ratio);
        base_gain.push(gain);
        damp_exp.push(exp);
    }
    (freq_mul, base_gain, damp_exp, lane_len_real)
}

fn partial_ratio(ratios: Option<&Arc<[f32]>>, genotype: &TimbreGenotype, idx: usize) -> f32 {
    if let Some(ratios) = ratios
        && let Some(&ratio) = ratios.get(idx)
    {
        return ratio.max(0.1);
    }
    harmonic_ratio(genotype, idx.saturating_add(1))
}

fn padded_unit_x(len: usize) -> Vec<f32> {
    vec![1.0; len]
}

fn round_up_to_8(len: usize) -> usize {
    (len + 7) & !7
}

pub(super) fn seeded_phase_state(state: &mut u64) -> [f32; 2] {
    const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
    let bits = splitmix64_next(state) >> 11;
    let phase = (bits as f64 * SCALE) as f32 * TAU;
    [phase.cos(), phase.sin()]
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "research")]
    mod research {
        use super::*;

        #[test]
        fn sounding_bank_projects_the_decaying_attack_at_its_rendered_age() {
            let mut snap = harmonic_snapshot(0.9);
            snap.ratios = Some(Arc::from([1., 2., 3., 4.]));
            let mut dry = OscillatorBank::from_snapshot(48000., &snap).unwrap();
            snap.attack_noise = 0.5;
            let mut wet = OscillatorBank::from_snapshot(48000., &snap).unwrap();
            dry.seed_phases(123);
            wet.seed_phases(123);
            let space = Log2Space::new(100., 6000., 96);
            for tick in 0..2000 {
                let signal = ArticulationSignal {
                    amplitude: (tick as f32 / 960.).min(1.),
                    is_active: tick < 700,
                    ..Default::default()
                };
                let impulse = if tick == 0 || tick == 1280 { 1. } else { 0. };
                for bank in [&mut dry, &mut wet] {
                    bank.at_tick(tick);
                    bank.phase3_carrier(320., impulse, true);
                    bank.attack_sample(320., tick, impulse, 1.);
                }
                if [0, 720, 1280, 1999].contains(&tick) {
                    let mut expected = vec![0.; space.n_bins()];
                    let mut reported = expected.clone();
                    dry.project_spectral(&mut expected, &space, &signal);
                    wet.project_spectral(&mut reported, &space, &signal);
                    let f = wet.bank_forecast(320., tick + 1, None).unwrap();
                    for i in 0..crate::life::sound::attack_noise::NOISE_LANES {
                        let [x, y, w, _] = f.burst.unwrap().point(i, tick);
                        let hz = (w * 48000. / std::f64::consts::TAU) as f32;
                        expected[space.nearest_index(hz)] += x.hypot(y) as f32;
                    }
                    assert!(
                        expected
                            .iter()
                            .zip(reported)
                            .all(|(a, b)| (a - b).abs() < 1e-6)
                    );
                }
            }
        }

        #[test]
        fn sustained_carrier_norm_stays_bounded_with_motion_and_closed_control() {
            // 20 million samples span both signs of f32 rotation-radius error.
            // The 2e-4 squared-norm budget includes 64 steps of two rounded rotations.
            for motion in [0.0, 0.4] {
                let mut snapshot = harmonic_snapshot(motion);
                snapshot.ratios = Some(Arc::from([1., 1.5, 2., 3., 4., 5., 6., 7., 8.]));
                let mut bank = OscillatorBank::from_snapshot(48_000., &snapshot).unwrap();
                bank.seed_phases(42);
                let mut maximum = 0.0_f64;
                for tick in 0..10_000_000 {
                    let sample = bank.phase3_carrier(220., 0., tick < 5_000_000);
                    assert!(sample.is_finite());
                    if tick % 4093 == 0 {
                        for lane in 0..bank.active_lane_len {
                            let norm =
                                f64::from(bank.x[lane]).powi(2) + f64::from(bank.y[lane]).powi(2);
                            maximum = maximum.max((norm - 1.).abs());
                            assert!(
                                maximum < 2e-4,
                                "motion={motion} tick={tick} lane={lane} norm={norm}"
                            );
                        }
                    }
                }
                eprintln!("sustained carrier motion={motion} max norm-squared error={maximum}");
            }
        }

        #[test]
        fn norm_correction_preserves_phase_seed_and_culled_lanes() {
            let mut bank = OscillatorBank::from_snapshot(48_000., &harmonic_snapshot(0.)).unwrap();
            bank.seed_phases(73);
            bank.phase3_carrier(220., 0., true);
            let mut seed = 73;
            let [x, y] = seeded_phase_state(&mut seed);
            let [c, s] = [bank.rot_c[0], bank.rot_s[0]];
            let expected = [c * x - s * y, s * x + c * y];
            assert!((bank.x[0] * expected[1] - bank.y[0] * expected[0]).abs() < 1e-6);
            bank.phase3_carrier(20_000., 0., true);
            let frozen = [bank.x[1], bank.y[1]];
            for _ in 0..129 {
                bank.phase3_carrier(20_000., 0., true);
            }
            assert_eq!([bank.x[1], bank.y[1]], frozen);
            // Short repeated activations cannot evade the render-clock correction.
            for _ in 0..10_000 {
                bank.phase3_carrier(220., 0., true);
                bank.phase3_carrier(20_000., 0., true);
            }
            for lane in 0..bank.lane_len_real {
                assert!((bank.x[lane].hypot(bank.y[lane]) - 1.).abs() < 1e-5);
            }
            // A positive radial correction preserves angle, even at a cadence boundary.
            bank.x[0] = 0.6 * 1.00001;
            bank.y[0] = 0.8 * 1.00001;
            bank.norm_counter = 0;
            bank.advance_norm_correction();
            assert!((bank.x[0] * 0.8 - bank.y[0] * 0.6).abs() < 1e-7);
        }

        #[test]
        fn oscillator_forecasts_keep_the_carrier_radius_at_distant_ticks() {
            use crate::life::sound::sine_forecast::SineForecast;
            let mut bank = OscillatorBank::from_snapshot(48_000., &harmonic_snapshot(0.)).unwrap();
            for _ in 0..8192 {
                bank.phase3_carrier(220., 0., true);
            }
            let forecast = bank.bank_forecast(220., 8192, None).unwrap();
            let sine = SineForecast {
                first_sample: 8192,
                state: [bank.x[0], bank.y[0]],
                rotation: [bank.rot_c[0], bank.rot_s[0]],
                boost: 0.,
                boost_decay: 1.,
            };
            let reference = sine.at(8192).unwrap();
            let radius = reference[0].hypot(reference[1]);
            for tick in [8192, 48_000 * 3600, 48_000 * 36_000, 1_000_000_000_000] {
                let predicted = sine.at(tick).unwrap();
                assert!((predicted[0].hypot(predicted[1]) - radius).abs() < 1e-12);
                let initial = forecast.lane_at(0, 8192).unwrap();
                let predicted = forecast.lane_at(0, tick).unwrap();
                assert!(
                    (predicted[0].hypot(predicted[1]) - initial[0].hypot(initial[1])).abs() < 1e-12
                );
            }
        }

        #[test]
        #[cfg(feature = "profile-alloc")]
        fn oscillator_norm_correction_has_no_steady_state_allocations() {
            let mut bank = OscillatorBank::from_snapshot(48_000., &harmonic_snapshot(0.4)).unwrap();
            bank.seed_phases(42);
            bank.phase3_carrier(220., 0., true);
            crate::runtime_profile::begin_allocations();
            for tick in 0..48_000 {
                std::hint::black_box(bank.phase3_carrier(220., 0., tick < 24_000));
            }
            let counts = crate::runtime_profile::finish_allocations().unwrap();
            assert_eq!(counts.count, 0);
            assert_eq!(counts.bytes, 0);
            eprintln!("oscillator normalization allocations={counts:?}");
        }

        #[test]
        #[ignore = "manual normalization cost measurement; no timing acceptance threshold"]
        fn oscillator_norm_correction_cost_probe() {
            for motion in [0., 0.1] {
                for lanes in [1, 9, 48] {
                    let mut snapshot = harmonic_snapshot(motion);
                    snapshot.ratios = Some(Arc::from(vec![1.; lanes]));
                    let mut initial = OscillatorBank::from_snapshot(48_000., &snapshot).unwrap();
                    initial.phase3_carrier(220., 0., true);
                    for corrected in [false, true, true, false] {
                        let mut bank = initial.clone();
                        let began = crate::clock::Instant::now();
                        for _ in 0..2_000_000 {
                            if corrected {
                                bank.advance_norm_correction();
                            }
                            let sample = dispatch!(Level::baseline(), simd => {
                                bank.process_sample_lanes(simd)
                            });
                            std::hint::black_box(sample);
                        }
                        eprintln!(
                            "NORM_COST motion={motion} lanes={lanes} corrected={corrected} ns_per_sample={}",
                            began.elapsed().as_nanos() as f64 / 2_000_000.
                        );
                    }
                }
            }
        }

        #[test]
        fn native_carrier_matches_legacy_kernel_with_motion_spectral_and_pitch_updates() {
            for kind in [BodyKind::Sine, BodyKind::Harmonic] {
                for motion in [0.0, 0.2] {
                    for unison in [1, 3] {
                        let mut snapshot = harmonic_snapshot(motion);
                        snapshot.kind = kind;
                        snapshot.unison = unison;
                        snapshot.spread = 0.1;
                        let mut legacy =
                            OscillatorBank::from_snapshot(48_000.0, &snapshot).unwrap();
                        legacy.seed_phases(73);
                        let mut native = legacy.clone();
                        for tick in 0..48_000 {
                            let pitch = if tick < 12_037 { 220.0 } else { 330.0 };
                            let drive = if tick == 0 || tick == 8_013 { 1.0 } else { 0.0 };
                            let gain = native.excitation_gain(drive);
                            let actual = gain * native.phase3_carrier(pitch, drive, true);
                            let mut expected = [0.0];
                            legacy.render_block(
                                &[drive],
                                ToneControlBlock {
                                    pitch_hz: ControlRamp {
                                        start: pitch,
                                        step: 0.0,
                                    },
                                    amp: ControlRamp {
                                        start: 1.0,
                                        step: 0.0,
                                    },
                                },
                                &mut expected,
                            );
                            assert_eq!(
                                actual.to_bits(),
                                expected[0].to_bits(),
                                "{kind:?} motion={motion} unison={unison} tick={tick}"
                            );
                            for (a, b) in native
                                .x
                                .iter()
                                .chain(&native.y)
                                .zip(legacy.x.iter().chain(&legacy.y))
                            {
                                assert_eq!(a.to_bits(), b.to_bits());
                            }
                            assert_eq!(native.pitch_counter, legacy.pitch_counter);
                            assert_eq!(native.motion_tick, legacy.motion_tick);
                        }
                    }
                }
            }
        }
    }

    use super::*;
    use crate::life::sound::control::{ControlRamp, ToneControlBlock};

    impl OscillatorBank {
        pub(in crate::life::sound) fn set_render_cost_oracle(&mut self, enabled: bool) {
            self.render_cost_oracle = enabled;
        }

        pub(in crate::life::sound) fn assert_render_state_bits(&self, other: &Self) {
            for (a, b) in [
                (&self.freq_mul, &other.freq_mul),
                (&self.base_gain, &other.base_gain),
                (&self.damp_exp, &other.damp_exp),
                (&self.x, &other.x),
                (&self.y, &other.y),
                (&self.rot_c, &other.rot_c),
                (&self.rot_s, &other.rot_s),
                (&self.gain_mask, &other.gain_mask),
            ] {
                assert_eq!(
                    a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
            let mut a = self.clone();
            let mut b = other.clone();
            a.render_cost_oracle = false;
            b.render_cost_oracle = false;
            // Debug uses round-trip representations for the remaining finite scalars.
            assert_eq!(format!("{a:?}"), format!("{b:?}"));
        }

        #[cfg(feature = "research")]
        pub(in crate::life::sound) fn spectral_state_for_test(&self) -> (f32, &[f32]) {
            (self.spectral_env, &self.gain_mask)
        }

        pub(in crate::life::sound) fn excitation_gain_for_test(&self) -> f32 {
            if self.is_sine() {
                1.0
            } else {
                1.0 + 0.25 * self.drive_env
            }
        }

        pub(super) fn refresh_pitch_state_oracle(&mut self, nominal_pitch_hz: f32) {
            self.rebuild_count = self.rebuild_count.saturating_add(1);

            if !nominal_pitch_hz.is_finite() || nominal_pitch_hz <= 0.0 {
                self.gain_mask.fill(0.0);
                self.active_lane_len = 0;
                self.last_modes_len = 0;
                self.last_built_pitch_hz = nominal_pitch_hz;
                return;
            }

            if nominal_pitch_hz.to_bits() != self.last_built_pitch_hz.to_bits() {
                self.motion_block = None;
            }
            let max_freq_hz = (self.fs * 0.49).max(1.0);

            self.active_lane_len = 0;
            self.last_modes_len = 0;
            let mut culled_from = self.lane_len_real;
            for idx in 0..self.lane_len_real {
                let freq_hz = nominal_pitch_hz * self.freq_mul[idx];
                let is_active = freq_hz.is_finite() && freq_hz > 0.0 && freq_hz <= max_freq_hz;
                if !is_active {
                    culled_from = idx;
                    break;
                }

                // The motion refresh owns these rotations even between pitch refreshes.
                if !self.moving {
                    let dphi = TAU * freq_hz / self.fs;
                    self.rot_c[idx] = dphi.cos();
                    self.rot_s[idx] = dphi.sin();
                }
                self.gain_mask[idx] = self.base_gain[idx];
                self.last_modes_len += 1;
                self.active_lane_len = idx + 1;
            }
            for idx in culled_from..self.lane_len_real {
                self.gain_mask[idx] = 0.0;
            }
            for idx in self.lane_len_real..self.lane_len_simd {
                self.rot_c[idx] = 1.0;
                self.rot_s[idx] = 0.0;
                self.gain_mask[idx] = 0.0;
            }

            self.apply_phase_seed_if_needed();
            // Newly unculled lanes must be corrected before they rotate again.
            if nominal_pitch_hz.to_bits() != self.last_built_pitch_hz.to_bits() {
                self.norm_counter = 0;
            }
            self.last_built_pitch_hz = nominal_pitch_hz;
        }

        /// Per-lane reference for the rotation kernel.
        fn process_sample_basic(&mut self) -> f32 {
            let mut out = 0.0;
            for idx in 0..self.active_lane_len {
                let (x0, y0) = (self.x[idx], self.y[idx]);
                let (c, s) = (self.rot_c[idx], self.rot_s[idx]);
                let x1 = c * x0 - s * y0;
                let y1 = s * x0 + c * y0;
                self.x[idx] = x1;
                self.y[idx] = y1;
                out += self.gain_mask[idx] * y1;
            }
            out
        }

        fn render_block_for_test(
            &mut self,
            drive: &[f32],
            ctrl: crate::life::sound::control::ToneControlBlock,
            out: &mut [f32],
            use_optimized: bool,
        ) {
            if out.is_empty() {
                return;
            }

            for (idx, y) in out.iter_mut().enumerate() {
                let tick = self.motion_tick;
                self.motion_tick = tick.saturating_add(1);
                let pitch_hz = ctrl.pitch_hz.start + ctrl.pitch_hz.step * idx as f32;
                let nominal_pitch_hz = if pitch_hz.is_finite() {
                    pitch_hz.max(1.0)
                } else {
                    pitch_hz
                };
                let amp = ctrl.amp.start + ctrl.amp.step * idx as f32;
                let drive_sample = drive.get(idx).copied().unwrap_or(0.0);
                let refreshed =
                    self.pitch_counter == 0 || self.needs_pitch_state_refresh(nominal_pitch_hz);
                if refreshed {
                    self.refresh_pitch_state(nominal_pitch_hz);
                }
                if self.moving {
                    self.refresh_motion_state(nominal_pitch_hz, tick);
                }
                if self.spectral_damping_active {
                    self.advance_spectral_env(drive_sample);
                    if refreshed {
                        self.apply_spectral_damping();
                    }
                }

                let sample = if use_optimized {
                    self.process_sample()
                } else {
                    self.advance_norm_correction();
                    self.process_sample_basic()
                };

                if amp.is_finite() {
                    let drive_gain = self.excitation_gain(drive_sample);
                    *y += amp.max(0.0) * drive_gain * sample;
                }

                self.pitch_counter = (self.pitch_counter + 1) % PITCH_REFRESH_PERIOD_SAMPLES;
            }
        }
    }

    fn harmonic_snapshot(motion: f32) -> BodySnapshot {
        BodySnapshot {
            kind: BodyKind::Harmonic,
            attack_noise: 0.,
            amp_scale: 1.0,
            brightness: 0.6,
            inharmonic: 0.0,
            spread: 0.0,
            unison: 1,
            motion,
            ratios: None,
        }
    }

    #[test]
    fn oscillator_bank_renders_finite_harmonic_signal() {
        let mut backend =
            OscillatorBank::from_snapshot(48_000.0, &harmonic_snapshot(0.2)).expect("backend");
        backend.seed_phases(123);
        let mut out = [0.0f32; 16];
        backend.render_block(
            &[0.0; 16],
            ToneControlBlock {
                pitch_hz: ControlRamp {
                    start: 220.0,
                    step: 0.0,
                },
                amp: ControlRamp {
                    start: 0.5,
                    step: 0.0,
                },
            },
            &mut out,
        );
        assert!(out.iter().all(|s| s.is_finite()));
        assert!(out.iter().any(|s| s.abs() > 1e-7));
    }

    #[test]
    fn oscillator_bank_limits_modes_by_nominal_pitch() {
        let mut backend =
            OscillatorBank::from_snapshot(48_000.0, &harmonic_snapshot(0.0)).expect("backend");
        let mut out = [0.0f32; 1];
        backend.render_block(
            &[0.0],
            ToneControlBlock {
                pitch_hz: ControlRamp {
                    start: 4_000.0,
                    step: 0.0,
                },
                amp: ControlRamp {
                    start: 0.0,
                    step: 0.0,
                },
            },
            &mut out,
        );
        assert_eq!(backend.last_modes_len(), 5);
    }

    #[test]
    fn harmonic_drive_changes_rendered_level() {
        let snapshot = harmonic_snapshot(0.0);
        let mut dry = OscillatorBank::from_snapshot(48_000.0, &snapshot).expect("backend");
        dry.seed_phases(123);
        let mut wet = dry.clone();
        let mut dry_out = [0.0f32; 16];
        let mut wet_out = [0.0f32; 16];
        let ctrl = ToneControlBlock {
            pitch_hz: ControlRamp {
                start: 220.0,
                step: 0.0,
            },
            amp: ControlRamp {
                start: 0.5,
                step: 0.0,
            },
        };
        dry.render_block(&[0.0; 16], ctrl, &mut dry_out);
        wet.render_block(&[1.0; 16], ctrl, &mut wet_out);
        let dry_peak = dry_out.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        let wet_peak = wet_out.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(
            wet_peak > dry_peak,
            "drive should raise level: dry={dry_peak} wet={wet_peak}"
        );
    }

    #[test]
    fn static_harmonic_block_rebuilds_once() {
        let mut backend =
            OscillatorBank::from_snapshot(48_000.0, &harmonic_snapshot(0.0)).expect("backend");
        let mut out = [0.0f32; 8];
        backend.render_block(
            &[0.0; 8],
            ToneControlBlock {
                pitch_hz: ControlRamp {
                    start: 220.0,
                    step: 0.0,
                },
                amp: ControlRamp {
                    start: 0.5,
                    step: 0.0,
                },
            },
            &mut out,
        );
        assert_eq!(backend.rebuild_count, 1);
    }

    #[test]
    fn motion_harmonic_block_rebuilds_once() {
        let mut backend =
            OscillatorBank::from_snapshot(48_000.0, &harmonic_snapshot(0.4)).expect("backend");
        let mut out = [0.0f32; 8];
        backend.render_block(
            &[0.0; 8],
            ToneControlBlock {
                pitch_hz: ControlRamp {
                    start: 220.0,
                    step: 0.0,
                },
                amp: ControlRamp {
                    start: 0.5,
                    step: 0.0,
                },
            },
            &mut out,
        );
        assert_eq!(backend.rebuild_count, 1);
    }

    #[test]
    fn pitch_refresh_runs_every_sixty_four_samples() {
        let mut backend =
            OscillatorBank::from_snapshot(48_000.0, &harmonic_snapshot(0.0)).expect("backend");
        let mut out = [0.0f32; 128];
        backend.render_block(
            &[0.0; 128],
            ToneControlBlock {
                pitch_hz: ControlRamp {
                    start: 220.0,
                    step: 0.0,
                },
                amp: ControlRamp {
                    start: 0.5,
                    step: 0.0,
                },
            },
            &mut out,
        );
        assert_eq!(backend.rebuild_count, 2);
    }

    #[test]
    fn motion_refresh_runs_every_sixty_four_samples() {
        let mut backend =
            OscillatorBank::from_snapshot(48_000.0, &harmonic_snapshot(2.0)).expect("backend");
        let mut out = [0.0f32; 128];
        backend.render_block(
            &[0.0; 128],
            ToneControlBlock {
                pitch_hz: ControlRamp {
                    start: 220.0,
                    step: 0.0,
                },
                amp: ControlRamp {
                    start: 0.5,
                    step: 0.0,
                },
            },
            &mut out,
        );
        assert_eq!(backend.motion_refresh_count, 2);
    }

    #[test]
    fn both_renderers_preserve_lane_ratios_on_the_generation_clock() {
        let fs = 48000.;
        let clock = MotionClock {
            birth: 199,
            seed: 4129,
        };
        for unison in [1, 3] {
            let mut snapshot = harmonic_snapshot(24.5);
            snapshot.unison = unison;
            snapshot.spread = 0.35;
            snapshot.ratios = Some(Arc::from([1., 2., 3., 4.]));
            let mut legacy = OscillatorBank::from_snapshot(fs, &snapshot).unwrap();
            legacy.set_motion_clock(clock);
            #[cfg(feature = "research")]
            let mut bank = legacy.clone();
            for tick in clock.birth..clock.birth + 2500 {
                let states: Vec<_> = legacy
                    .x
                    .iter()
                    .copied()
                    .zip(legacy.y.iter().copied())
                    .collect();
                #[cfg(feature = "research")]
                {
                    bank.at_tick(tick);
                    bank.phase3_carrier(200., 0., true);
                }
                legacy.at_tick(tick);
                legacy.render_block(
                    &[0.],
                    ToneControlBlock {
                        pitch_hz: super::super::ControlRamp {
                            start: 200.,
                            step: 0.,
                        },
                        amp: super::super::ControlRamp {
                            start: 1.,
                            step: 0.,
                        },
                    },
                    &mut [0.],
                );
                let base = 200. * (1. + clock.offset(tick, fs, 24.5));
                for i in 0..legacy.active_lane_len {
                    let (x, y) = states[i];
                    let after = (legacy.x[i], legacy.y[i]);
                    let delta = (after.1 * x - after.0 * y).atan2(after.0 * x + after.1 * y);
                    let hz = delta * fs / TAU;
                    assert!(
                        (hz - base * legacy.freq_mul[i]).abs() < 0.01,
                        "unison={unison} tick={tick} lane={i} hz={hz}"
                    );
                    #[cfg(feature = "research")]
                    assert_eq!(after, (bank.x[i], bank.y[i]));
                }
            }
        }
    }

    #[test]
    fn motion_phase_matches_refresh_cadence() {
        let mut backend =
            OscillatorBank::from_snapshot(48_000.0, &harmonic_snapshot(2.0)).expect("backend");
        let mut out = [0.0f32; 128];
        backend.render_block(
            &[0.0; 128],
            ToneControlBlock {
                pitch_hz: ControlRamp {
                    start: 220.0,
                    step: 0.0,
                },
                amp: ControlRamp {
                    start: 0.5,
                    step: 0.0,
                },
            },
            &mut out,
        );
        assert_eq!(backend.motion_block, Some(1));
        assert_eq!(backend.motion_tick, 128);
    }

    #[test]
    fn pitch_start_change_refreshes_immediately() {
        let mut backend =
            OscillatorBank::from_snapshot(48_000.0, &harmonic_snapshot(0.0)).expect("backend");
        let ctrl_a = ToneControlBlock {
            pitch_hz: ControlRamp {
                start: 220.0,
                step: 0.0,
            },
            amp: ControlRamp {
                start: 0.5,
                step: 0.0,
            },
        };
        let ctrl_b = ToneControlBlock {
            pitch_hz: ControlRamp {
                start: 330.0,
                step: 0.0,
            },
            amp: ControlRamp {
                start: 0.5,
                step: 0.0,
            },
        };
        let mut out = [0.0f32; 1];
        backend.render_block(&[0.0], ctrl_a, &mut out);
        backend.render_block(&[0.0], ctrl_b, &mut out);
        assert_eq!(backend.rebuild_count, 2);
    }

    #[test]
    fn conservative_nyquist_mask_zeros_high_lanes() {
        let mut backend =
            OscillatorBank::from_snapshot(48_000.0, &harmonic_snapshot(0.0)).expect("backend");
        backend.refresh_pitch_state(4_000.0);
        assert_eq!(backend.active_lane_len, 5);
        assert_eq!(
            backend.gain_mask[..backend.lane_len_real]
                .iter()
                .filter(|gain| **gain > 0.0)
                .count(),
            5
        );
    }

    #[test]
    fn upward_pitch_ramp_keeps_partials_until_actual_nyquist_crossing() {
        let mut backend =
            OscillatorBank::from_snapshot(48_000.0, &harmonic_snapshot(0.0)).expect("backend");
        backend.refresh_pitch_state(3_900.0);
        assert_eq!(backend.last_modes_len(), 6);
        assert_eq!(backend.active_lane_len, 6);
    }

    #[test]
    fn fully_culled_pitch_does_not_refresh_when_unchanged() {
        let mut backend =
            OscillatorBank::from_snapshot(48_000.0, &harmonic_snapshot(0.0)).expect("backend");
        let ctrl = ToneControlBlock {
            pitch_hz: ControlRamp {
                start: 48_000.0,
                step: 0.0,
            },
            amp: ControlRamp {
                start: 0.5,
                step: 0.0,
            },
        };
        let mut out = [0.0f32; 1];
        backend.render_block(&[0.0], ctrl, &mut out);
        backend.render_block(&[0.0], ctrl, &mut out);
        assert_eq!(backend.rebuild_count, 1);
        assert_eq!(backend.active_lane_len, 0);
    }

    #[test]
    fn padding_lanes_stay_silent() {
        let snapshot = BodySnapshot {
            kind: BodyKind::Harmonic,
            attack_noise: 0.,
            amp_scale: 1.0,
            brightness: 0.6,
            inharmonic: 0.0,
            spread: 0.5,
            unison: 3,
            motion: 0.0,
            ratios: Some(Arc::<[f32]>::from(vec![1.0, 2.0, 3.0])),
        };
        let backend = OscillatorBank::from_snapshot(48_000.0, &snapshot).expect("backend");
        assert_eq!(backend.lane_len_real, 9);
        assert_eq!(backend.lane_len_simd, 16);
        assert!(backend.base_gain[9..].iter().all(|gain| *gain == 0.0));
    }

    #[test]
    fn optimized_kernel_matches_basic_kernel() {
        let snapshot = BodySnapshot {
            kind: BodyKind::Harmonic,
            attack_noise: 0.,
            amp_scale: 1.0,
            brightness: 0.6,
            inharmonic: 0.0,
            spread: 0.5,
            unison: 3,
            motion: 0.4,
            ratios: Some(Arc::<[f32]>::from(vec![1.0, 2.3, 3.7])),
        };
        let ctrl = ToneControlBlock {
            pitch_hz: ControlRamp {
                start: 220.0,
                step: 1.25,
            },
            amp: ControlRamp {
                start: 0.5,
                step: -0.001,
            },
        };
        let drive = vec![0.15; 96];
        let mut basic = OscillatorBank::from_snapshot(48_000.0, &snapshot).expect("basic");
        let mut optimized = basic.clone();
        basic.seed_phases(42);
        optimized.seed_phases(42);
        let mut out_basic = vec![0.0f32; drive.len()];
        let mut out_optimized = vec![0.0f32; drive.len()];

        basic.render_block_for_test(&drive, ctrl, &mut out_basic, false);
        optimized.render_block_for_test(&drive, ctrl, &mut out_optimized, true);

        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&out_basic), bits(&out_optimized));
        assert_eq!(bits(&basic.x), bits(&optimized.x));
        assert_eq!(bits(&basic.y), bits(&optimized.y));
    }

    fn steady_ctrl(pitch_hz: f32, amp: f32) -> ToneControlBlock {
        ToneControlBlock {
            pitch_hz: ControlRamp {
                start: pitch_hz,
                step: 0.0,
            },
            amp: ControlRamp {
                start: amp,
                step: 0.0,
            },
        }
    }

    // Highest active partial gain relative to the fundamental.
    fn upper_over_fundamental(bank: &OscillatorBank) -> f32 {
        let hi = bank.active_lane_len.saturating_sub(1);
        bank.gain_mask[hi] / bank.gain_mask[0].max(1e-12)
    }

    #[test]
    fn upper_partials_thin_as_ringing_note_decays() {
        let mut bank =
            OscillatorBank::from_snapshot(48_000.0, &harmonic_snapshot(0.0)).expect("backend");
        bank.seed_phases(7);
        let ctrl = steady_ctrl(220.0, 0.5);

        // Impulse on the first sample: brightest attack (energy = 1, no damping).
        let mut drive = [0.0f32; 64];
        drive[0] = 1.0;
        let mut block = [0.0f32; 64];
        bank.render_block(&drive, ctrl, &mut block);
        let bright_ratio = upper_over_fundamental(&bank);

        // Ring down for ~2 s with no drive: energy falls toward the floor.
        let silent = [0.0f32; 64];
        for _ in 0..(2 * 48_000 / 64) {
            block.fill(0.0);
            bank.render_block(&silent, ctrl, &mut block);
        }
        let dark_ratio = upper_over_fundamental(&bank);

        assert!(
            dark_ratio < bright_ratio,
            "sustain must be darker than attack: bright={bright_ratio} dark={dark_ratio}"
        );
    }

    #[test]
    fn ringing_harmonic_stays_audible_and_respects_energy_floor() {
        let mut bank =
            OscillatorBank::from_snapshot(48_000.0, &harmonic_snapshot(0.0)).expect("backend");
        bank.seed_phases(11);
        let ctrl = steady_ctrl(220.0, 0.5);

        let mut drive = [0.0f32; 64];
        drive[0] = 1.0;
        let mut block = [0.0f32; 64];
        bank.render_block(&drive, ctrl, &mut block);

        let silent = [0.0f32; 64];
        for _ in 0..(2 * 48_000 / 64) {
            block.fill(0.0);
            bank.render_block(&silent, ctrl, &mut block);
        }
        let peak = block.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak > 1e-4, "ringing note should stay audible: peak={peak}");

        // Effective gains never drop below the floor-implied bound.
        for idx in 0..bank.active_lane_len {
            let bound = bank.base_gain[idx] * SPECTRAL_ENERGY_FLOOR.powf(bank.damp_exp[idx]);
            assert!(
                bank.gain_mask[idx] >= bound - 1e-6,
                "lane {idx} fell below floor bound"
            );
        }
    }

    #[test]
    fn identical_drive_produces_identical_output() {
        let snapshot = harmonic_snapshot(0.0);
        let mut a = OscillatorBank::from_snapshot(48_000.0, &snapshot).expect("a");
        a.seed_phases(99);
        let mut b = a.clone();
        let ctrl = steady_ctrl(220.0, 0.5);
        let drive: Vec<f32> = (0..256)
            .map(|i| if i % 40 == 0 { 0.7 } else { 0.0 })
            .collect();
        let mut out_a = vec![0.0f32; drive.len()];
        let mut out_b = vec![0.0f32; drive.len()];
        a.render_block(&drive, ctrl, &mut out_a);
        b.render_block(&drive, ctrl, &mut out_b);
        assert_eq!(out_a, out_b);
    }

    #[test]
    fn sine_profile_skips_damping_machinery() {
        let snapshot = BodySnapshot {
            kind: BodyKind::Sine,
            attack_noise: 0.,
            amp_scale: 1.0,
            brightness: 0.0,
            inharmonic: 0.0,
            spread: 0.0,
            unison: 1,
            motion: 0.0,
            ratios: None,
        };
        let mut bank = OscillatorBank::from_snapshot(48_000.0, &snapshot).expect("backend");
        assert!(!bank.spectral_damping_active);
        bank.seed_phases(3);
        let ctrl = steady_ctrl(440.0, 0.5);
        // Heavy drive must not engage any damping state for Sine.
        let drive = [1.0f32; 64];
        let mut block = [0.0f32; 64];
        bank.render_block(&drive, ctrl, &mut block);
        assert_eq!(bank.spectral_env, 0.0);
        for idx in 0..bank.active_lane_len {
            assert_eq!(bank.gain_mask[idx], bank.base_gain[idx]);
        }
    }

    #[test]
    fn render_block_matches_per_sample_basic_across_tails_and_edge_cases() {
        let assert_same_state = |label: &str, a: &OscillatorBank, b: &OscillatorBank| {
            assert_eq!(
                a.active_lane_len, b.active_lane_len,
                "{label}: active_lane_len"
            );
            assert_eq!(a.pitch_counter, b.pitch_counter, "{label}: pitch_counter");
            assert_eq!(a.norm_counter, b.norm_counter, "{label}: norm_counter");
            assert_eq!(a.rebuild_count, b.rebuild_count, "{label}: rebuild_count");
            assert_eq!(
                a.drive_env.to_bits(),
                b.drive_env.to_bits(),
                "{label}: drive_env"
            );
            assert_eq!(
                a.spectral_env.to_bits(),
                b.spectral_env.to_bits(),
                "{label}: spectral_env"
            );
            assert_eq!(
                a.x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label}: x (including frozen culled lanes)"
            );
            assert_eq!(
                a.y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label}: y (including frozen culled lanes)"
            );
            assert_eq!(
                a.gain_mask.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.gain_mask.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label}: gain_mask"
            );
        };

        // 1. All lane counts / tail remainders + independently offset (pitch_counter, norm_counter)
        //    + nonzero initial output + short drive slice + continuation.
        for lanes in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 24] {
            for (init_p, init_n) in [(0, 0), (63, 0), (0, 63), (63, 63), (17, 41)] {
                let mut snapshot = harmonic_snapshot(0.0);
                snapshot.ratios =
                    Some(Arc::from((1..=lanes).map(|k| k as f32).collect::<Vec<_>>()));
                let mut actual = OscillatorBank::from_snapshot(48_000.0, &snapshot).unwrap();
                actual.seed_phases(100 + lanes as u64);
                actual.pitch_counter = init_p;
                actual.norm_counter = init_n;
                // Pre-initialize at a different pitch to exercise pitch-triggered norm reset on sample 0.
                let mut warmup = [0.0f32; 1];
                actual.render_block(&[0.5], steady_ctrl(220.0, 0.25), &mut warmup);
                actual.pitch_counter = init_p;
                actual.norm_counter = init_n;
                let mut expected = actual.clone();

                let drive = [0.75f32; 37]; // deliberately shorter than out (145)
                let ctrl = ToneControlBlock {
                    pitch_hz: ControlRamp {
                        start: 330.0,
                        step: 0.0,
                    },
                    amp: ControlRamp {
                        start: 0.2,
                        step: 0.001,
                    },
                };
                let mut out_actual: Vec<f32> = (0..145).map(|i| (i as f32 - 70.0) * 1e-3).collect();
                let mut out_expected = out_actual.clone();
                actual.render_block(&drive, ctrl, &mut out_actual);
                expected.render_block_for_test(&drive, ctrl, &mut out_expected, false);

                let tag = format!("lanes={lanes} p={init_p} n={init_n}");
                assert_eq!(
                    out_actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    out_expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{tag}: output bits"
                );
                assert_same_state(&tag, &actual, &expected);

                // Continue with ordinary single-sample rendering to catch any latent counter drift.
                for step in 0..8 {
                    let mut sa = [0.0f32; 1];
                    let mut se = [0.0f32; 1];
                    let d = [if step == 3 { 0.4 } else { 0.0 }];
                    actual.render_block(&d, steady_ctrl(330.0, 0.3), &mut sa);
                    expected.render_block_for_test(&d, steady_ctrl(330.0, 0.3), &mut se, false);
                    assert_eq!(sa[0].to_bits(), se[0].to_bits(), "{tag}: cont {step}");
                }
                assert_same_state(&format!("{tag} cont"), &actual, &expected);
            }
        }

        // 2. Zero active lanes, Nyquist cull -> uncull (frozen culled lanes), signed-zero amp=0,
        //    and NaN / Inf amp skipping both excitation_gain and output addition.
        let mut snapshot = harmonic_snapshot(0.0);
        snapshot.ratios = Some(Arc::from(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        let mut actual = OscillatorBank::from_snapshot(48_000.0, &snapshot).unwrap();
        actual.seed_phases(777);
        let mut expected = actual.clone();

        // High pitch culls upper lanes (6000 Hz * 4 = 24000 > 23520 -> 3 active, 3 culled).
        let drive = [0.8f32; 96];
        let mut a1 = [0.0f32; 96];
        let mut e1 = [0.0f32; 96];
        actual.render_block(&drive, steady_ctrl(6_000.0, 0.5), &mut a1);
        expected.render_block_for_test(&drive, steady_ctrl(6_000.0, 0.5), &mut e1, false);
        assert_eq!(actual.active_lane_len, 3);
        assert_eq!(
            a1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            e1.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_same_state("culled", &actual, &expected);

        // Zero active lanes (above Nyquist: 30_000 Hz).
        let mut a_zero = [0.25f32; 70];
        let mut e_zero = a_zero;
        actual.render_block(&drive[..70], steady_ctrl(30_000.0, 0.5), &mut a_zero);
        expected.render_block_for_test(
            &drive[..70],
            steady_ctrl(30_000.0, 0.5),
            &mut e_zero,
            false,
        );
        assert_eq!(actual.active_lane_len, 0);
        assert_eq!(
            a_zero.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            e_zero.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_same_state("zero_lanes", &actual, &expected);

        // Uncull back to all 6 lanes, signed-zero (amp == 0.0, negative carrier -> +0.0).
        let mut a_sz = [0.0f32; 80];
        let mut e_sz = [0.0f32; 80];
        actual.render_block(&drive[..80], steady_ctrl(220.0, 0.0), &mut a_sz);
        expected.render_block_for_test(&drive[..80], steady_ctrl(220.0, 0.0), &mut e_sz, false);
        assert_eq!(actual.active_lane_len, 6);
        assert_eq!(
            a_sz.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            e_sz.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_same_state("uncull_signed_zero", &actual, &expected);

        // Non-finite amp (NaN, +Inf, -Inf) must skip both excitation_gain and output addition.
        for bad_amp in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut a_bad = [0.125f32; 32];
            let mut e_bad = a_bad;
            let ctrl = steady_ctrl(220.0, bad_amp);
            actual.render_block(&[1.0; 32], ctrl, &mut a_bad);
            expected.render_block_for_test(&[1.0; 32], ctrl, &mut e_bad, false);
            assert_eq!(
                a_bad.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                e_bad.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "bad_amp={bad_amp}"
            );
            assert_same_state(&format!("bad_amp={bad_amp}"), &actual, &expected);
        }
    }

    #[test]
    fn drive_and_spectral_envelopes_flush_before_subnormals() {
        let snapshot = BodySnapshot {
            kind: BodyKind::Harmonic,
            attack_noise: 0.0,
            amp_scale: 1.0,
            brightness: 0.25,
            inharmonic: 0.0,
            spread: 0.0,
            unison: 1,
            motion: 0.0,
            ratios: None,
        };
        let mut bank = OscillatorBank::from_snapshot(48_000.0, &snapshot).expect("backend");
        bank.excitation_gain(1.0);
        bank.advance_spectral_env(1.0);
        // Step 50 s of free decay (> 43.67 s where un-flushed spectral_env hits subnormals).
        for sample in 0..(50 * 48_000) {
            let gain = bank.excitation_gain(0.0);
            bank.advance_spectral_env(0.0);
            assert!(
                !bank.drive_env.is_subnormal() && !bank.spectral_env.is_subnormal(),
                "subnormal envelope at sample {sample}"
            );
            assert!(gain.is_finite());
        }
        assert_eq!(bank.drive_env, 0.0);
        assert_eq!(bank.spectral_env, 0.0);
    }
}
