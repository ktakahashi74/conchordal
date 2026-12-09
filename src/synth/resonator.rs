//! Resonator bank using a damped Modified Coupled Form (Hz, sec).
//! x = r*(x - e*y) + b1*u, y = r*(e*x + y) + b2*u

#[cfg(feature = "research")]
#[path = "resonator/body_probe.rs"]
mod body_probe;

use crate::core::float::splitmix64_next;
use crate::synth::SynthError;
use crate::synth::modes::{ModeParams, compile_mode};
use fearless_simd::{Level, Simd, dispatch, f32x8, prelude::*};
use std::f32::consts::PI;

#[inline]
fn splitmix64_unit_f32(state: &mut u64) -> f32 {
    const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
    let bits = splitmix64_next(state) >> 11;
    (bits as f64 * SCALE) as f32
}

/// Seed mixing shared by the renderer and its read-only forecast.
pub(crate) fn input_phase_seed(seed: u64, active_len: usize) -> u64 {
    seed ^ ((active_len as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93))
}

/// One seeded input coupling. An unusable magnitude consumes no random draw.
pub(crate) fn seeded_input_coupling(state: &mut u64, mag: f32) -> Option<[f32; 2]> {
    if !mag.is_finite() || mag <= 0.0 {
        return None;
    }
    let phase = splitmix64_unit_f32(state) * (2.0 * PI);
    Some([mag * phase.cos(), mag * phase.sin()])
}

// Flush decayed modal states on a fixed 64-sample cadence at -300 dBFS (1e-15),
// independent of caller block size. At 48 kHz and the 5 ms minimum T60 clamp,
// r^64 >= 0.158, keeping nonzero states well above f32::MIN_POSITIVE across hops
// up to the maximum legal 4096-sample hop.
const RESONATOR_FLUSH_BLOCK: u16 = 64;
const RESONATOR_STATE_FLUSH: f32 = 1e-15;

/// Bank of resonators in a struct-of-arrays layout.
#[derive(Debug, Clone)]
pub struct ResonatorBank {
    fs: f32,
    capacity: usize,
    active_len: usize,
    flush_countdown: u16,
    x: Vec<f32>,
    y: Vec<f32>,
    e: Vec<f32>,
    r: Vec<f32>,
    b1: Vec<f32>,
    b2: Vec<f32>,
    gain: Vec<f32>,
}

impl ResonatorBank {
    /// Create a new bank with a fixed capacity.
    pub fn new(fs: f32, max_modes: usize) -> Result<Self, SynthError> {
        if !fs.is_finite() || fs <= 0.0 {
            return Err(SynthError::InvalidSampleRate);
        }

        let mut x = Vec::with_capacity(max_modes);
        x.resize(max_modes, 0.0);
        let mut y = Vec::with_capacity(max_modes);
        y.resize(max_modes, 0.0);
        let mut e = Vec::with_capacity(max_modes);
        e.resize(max_modes, 0.0);
        let mut r = Vec::with_capacity(max_modes);
        r.resize(max_modes, 0.0);
        let mut b1 = Vec::with_capacity(max_modes);
        b1.resize(max_modes, 0.0);
        let mut b2 = Vec::with_capacity(max_modes);
        b2.resize(max_modes, 0.0);
        let mut gain = Vec::with_capacity(max_modes);
        gain.resize(max_modes, 0.0);

        Ok(Self {
            fs,
            capacity: max_modes,
            active_len: 0,
            flush_countdown: RESONATOR_FLUSH_BLOCK,
            x,
            y,
            e,
            r,
            b1,
            b2,
            gain,
        })
    }

    /// Maximum number of modes.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Active number of modes.
    #[cfg(any(test, feature = "research"))]
    pub fn active_len(&self) -> usize {
        self.active_len
    }

    /// Reset all internal states to zero.
    #[cfg(test)]
    pub fn reset_state(&mut self) {
        self.x.fill(0.0);
        self.y.fill(0.0);
        self.flush_countdown = RESONATOR_FLUSH_BLOCK;
    }

    pub(crate) fn reset(&mut self) {
        self.active_len = 0;
        self.flush_countdown = RESONATOR_FLUSH_BLOCK;
        self.x.fill(0.0);
        self.y.fill(0.0);
        self.e.fill(0.0);
        self.r.fill(0.0);
        self.b1.fill(0.0);
        self.b2.fill(0.0);
        self.gain.fill(0.0);
    }

    #[inline]
    fn compile_mode_coefficients(&mut self, modes: &[ModeParams]) {
        for (i, params) in modes.iter().enumerate() {
            let coeffs = compile_mode(params, self.fs);
            self.e[i] = coeffs.e;
            self.r[i] = coeffs.r;
            self.b1[i] = coeffs.b1;
            self.b2[i] = coeffs.b2;
            self.gain[i] = coeffs.gain;
        }
    }

    /// Set mode parameters and compile coefficients, resetting state to zero.
    /// Runtime paths use `set_modes_preserve_state`; this stays for tests only.
    #[cfg(test)]
    pub fn set_modes(&mut self, modes: &[ModeParams]) -> Result<(), SynthError> {
        if modes.len() > self.capacity {
            return Err(SynthError::TooManyModes {
                requested: modes.len(),
                capacity: self.capacity,
            });
        }

        self.active_len = modes.len();
        self.reset_state();
        self.compile_mode_coefficients(modes);

        Ok(())
    }

    /// Set mode parameters and compile coefficients, preserving existing state where possible.
    pub fn set_modes_preserve_state(&mut self, modes: &[ModeParams]) -> Result<(), SynthError> {
        if modes.len() > self.capacity {
            return Err(SynthError::TooManyModes {
                requested: modes.len(),
                capacity: self.capacity,
            });
        }

        let old_len = self.active_len;
        let new_len = modes.len();
        self.active_len = new_len;

        if new_len > old_len {
            for i in old_len..new_len {
                self.x[i] = 0.0;
                self.y[i] = 0.0;
            }
        }
        self.compile_mode_coefficients(modes);

        Ok(())
    }

    /// Rotate per-mode input coupling phase deterministically from a seed.
    /// Magnitude `sqrt(b1^2 + b2^2)` is preserved for each active mode.
    pub fn randomize_input_phase_from_seed(&mut self, seed: u64) {
        let mut state = input_phase_seed(seed, self.active_len);
        for i in 0..self.active_len {
            let mag = (self.b1[i] * self.b1[i] + self.b2[i] * self.b2[i]).sqrt();
            if let Some([b1, b2]) = seeded_input_coupling(&mut state, mag) {
                self.b1[i] = b1;
                self.b2[i] = b2;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn assert_render_state_bits(&self, other: &Self) {
        assert_eq!(self.flush_countdown, other.flush_countdown);
        for (a, b) in [
            (&self.x, &other.x),
            (&self.y, &other.y),
            (&self.e, &other.e),
            (&self.r, &other.r),
            (&self.b1, &other.b1),
            (&self.b2, &other.b2),
            (&self.gain, &other.gain),
        ] {
            assert_eq!(
                a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }

    pub(crate) fn fs(&self) -> f32 {
        self.fs
    }

    /// Read-only `(x, y, r, e, gain)` of one active mode, for forecasts.
    #[cfg(any(test, feature = "research"))]
    pub(crate) fn mode_state(&self, idx: usize) -> Option<[f32; 5]> {
        (idx < self.active_len).then(|| {
            [
                self.x[idx],
                self.y[idx],
                self.r[idx],
                self.e[idx],
                self.gain[idx],
            ]
        })
    }

    /// Reference scalar MCF update with the same periodic state flush as `process_sample`.
    #[cfg(test)]
    fn process_sample_ref(&mut self, u: f32) -> f32 {
        let mut out = 0.0;
        for i in 0..self.active_len {
            let e = self.e[i];
            let r = self.r[i];
            let b1 = self.b1[i];
            let b2 = self.b2[i];
            let gain = self.gain[i];

            let x0 = self.x[i];
            let y0 = self.y[i];

            let x1 = r * (x0 - e * y0) + b1 * u;
            let y1 = r * (e * x1 + y0) + b2 * u;

            self.x[i] = x1;
            self.y[i] = y1;

            out += gain * y1;
        }
        self.tick_flush_cadence();
        out
    }

    /// Process a single sample with the damped MCF update. Per-sample calls use the
    /// compile-time baseline level (SSE2, NEON), which needs no runtime dispatch.
    /// Without `mul_add`, every level and the scalar tail match
    /// [`Self::process_sample_ref`] bit for bit.
    pub fn process_sample(&mut self, u: f32) -> f32 {
        let out = dispatch!(Level::baseline(), simd => self.process_sample_lanes(simd, u));
        self.tick_flush_cadence();
        out
    }

    #[inline(always)]
    fn process_sample_lanes<S: Simd>(&mut self, simd: S, u: f32) -> f32 {
        let n = self.active_len;
        let u8 = f32x8::splat(simd, u);
        let mut out = 0.0;
        let mut i = 0;
        while i + 8 <= n {
            let lanes = i..i + 8;
            let load = |values: &[f32]| f32x8::from_slice(simd, &values[lanes.clone()]);
            let (x0, y0, e, r) = (load(&self.x), load(&self.y), load(&self.e), load(&self.r));
            let x1 = r * (x0 - e * y0) + load(&self.b1) * u8;
            let y1 = r * (e * x1 + y0) + load(&self.b2) * u8;
            x1.store_slice(&mut self.x[lanes.clone()]);
            y1.store_slice(&mut self.y[lanes.clone()]);
            for (gain, y1) in self.gain[lanes].iter().zip(y1.to_array()) {
                out += gain * y1;
            }
            i += 8;
        }
        for i in i..n {
            let (x0, y0, e, r) = (self.x[i], self.y[i], self.e[i], self.r[i]);
            let x1 = r * (x0 - e * y0) + self.b1[i] * u;
            let y1 = r * (e * x1 + y0) + self.b2[i] * u;
            self.x[i] = x1;
            self.y[i] = y1;
            out += self.gain[i] * y1;
        }
        out
    }

    #[inline(always)]
    fn tick_flush_cadence(&mut self) {
        self.flush_countdown -= 1;
        if self.flush_countdown == 0 {
            self.flush_countdown = RESONATOR_FLUSH_BLOCK;
            self.flush_tiny_state();
        }
    }

    fn flush_tiny_state(&mut self) {
        for i in 0..self.active_len {
            if !(self.x[i].abs() >= RESONATOR_STATE_FLUSH
                || self.y[i].abs() >= RESONATOR_STATE_FLUSH)
            {
                self.x[i] = 0.0;
                self.y[i] = 0.0;
            }
        }
    }

    /// Process a mono block; input and output slices must be same length.
    #[cfg(test)]
    pub fn process_block_mono(&mut self, input: &[f32], output: &mut [f32]) {
        assert_eq!(input.len(), output.len());
        for (u, y) in input.iter().copied().zip(output.iter_mut()) {
            *y = self.process_sample(u);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_modes_rejects_over_capacity() {
        let mut bank = ResonatorBank::new(48_000.0, 1).unwrap();
        let modes = [
            ModeParams {
                freq_hz: 220.0,
                t60_s: 0.5,
                gain: 1.0,
                in_gain: 1.0,
            },
            ModeParams {
                freq_hz: 330.0,
                t60_s: 0.5,
                gain: 1.0,
                in_gain: 1.0,
            },
        ];
        let err = bank.set_modes(&modes).unwrap_err();
        assert_eq!(
            err,
            SynthError::TooManyModes {
                requested: 2,
                capacity: 1
            }
        );
    }

    #[test]
    fn process_block_is_deterministic() {
        let mut bank = ResonatorBank::new(48_000.0, 2).unwrap();
        let modes = [
            ModeParams {
                freq_hz: 220.0,
                t60_s: 0.3,
                gain: 0.8,
                in_gain: 0.5,
            },
            ModeParams {
                freq_hz: 440.0,
                t60_s: 0.2,
                gain: 0.4,
                in_gain: 0.3,
            },
        ];
        bank.set_modes(&modes).unwrap();

        let input: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.01).sin()).collect();
        let mut out_a = vec![0.0; input.len()];
        let mut out_b = vec![0.0; input.len()];

        bank.process_block_mono(&input, &mut out_a);
        bank.reset_state();
        bank.process_block_mono(&input, &mut out_b);

        for (a, b) in out_a.iter().zip(out_b.iter()) {
            assert_eq!(a, b);
        }
    }

    #[test]
    fn zero_input_does_not_grow() {
        let fs = 48_000.0;
        let mut bank = ResonatorBank::new(fs, 1).unwrap();
        let mode = ModeParams {
            freq_hz: 440.0,
            t60_s: 0.05,
            gain: 1.0,
            in_gain: 1.0,
        };
        bank.set_modes(&[mode]).unwrap();

        let _ = bank.process_sample(1.0);

        let mut max_abs: f32 = 0.0;
        let mut last: f32 = 0.0;
        for _ in 0..(fs as usize) {
            last = bank.process_sample(0.0);
            max_abs = max_abs.max(last.abs());
            assert!(last.is_finite());
        }

        assert!(max_abs < 2.0, "max_abs={max_abs}");
        assert!(last.abs() < 1.0e-2, "last={last}");
    }

    #[test]
    fn set_modes_does_not_reallocate() {
        let mut bank = ResonatorBank::new(48_000.0, 4).unwrap();
        let ptrs = (
            bank.x.as_ptr(),
            bank.y.as_ptr(),
            bank.e.as_ptr(),
            bank.r.as_ptr(),
            bank.b1.as_ptr(),
            bank.b2.as_ptr(),
            bank.gain.as_ptr(),
        );
        let caps = (
            bank.x.capacity(),
            bank.y.capacity(),
            bank.e.capacity(),
            bank.r.capacity(),
            bank.b1.capacity(),
            bank.b2.capacity(),
            bank.gain.capacity(),
        );

        let modes_a = [
            ModeParams {
                freq_hz: 220.0,
                t60_s: 0.5,
                gain: 1.0,
                in_gain: 0.1,
            },
            ModeParams {
                freq_hz: 330.0,
                t60_s: 0.3,
                gain: 0.5,
                in_gain: 0.2,
            },
        ];
        let modes_b = [ModeParams {
            freq_hz: 110.0,
            t60_s: 0.2,
            gain: 0.2,
            in_gain: 0.0,
        }];

        bank.set_modes(&modes_a).unwrap();
        assert_eq!(ptrs.0, bank.x.as_ptr());
        assert_eq!(ptrs.1, bank.y.as_ptr());
        assert_eq!(ptrs.2, bank.e.as_ptr());
        assert_eq!(ptrs.3, bank.r.as_ptr());
        assert_eq!(ptrs.4, bank.b1.as_ptr());
        assert_eq!(ptrs.5, bank.b2.as_ptr());
        assert_eq!(ptrs.6, bank.gain.as_ptr());
        assert_eq!(caps.0, bank.x.capacity());
        assert_eq!(caps.1, bank.y.capacity());
        assert_eq!(caps.2, bank.e.capacity());
        assert_eq!(caps.3, bank.r.capacity());
        assert_eq!(caps.4, bank.b1.capacity());
        assert_eq!(caps.5, bank.b2.capacity());
        assert_eq!(caps.6, bank.gain.capacity());

        bank.set_modes(&modes_b).unwrap();
        assert_eq!(ptrs.0, bank.x.as_ptr());
        assert_eq!(ptrs.1, bank.y.as_ptr());
        assert_eq!(ptrs.2, bank.e.as_ptr());
        assert_eq!(ptrs.3, bank.r.as_ptr());
        assert_eq!(ptrs.4, bank.b1.as_ptr());
        assert_eq!(ptrs.5, bank.b2.as_ptr());
        assert_eq!(ptrs.6, bank.gain.as_ptr());
        assert_eq!(caps.0, bank.x.capacity());
        assert_eq!(caps.1, bank.y.capacity());
        assert_eq!(caps.2, bank.e.capacity());
        assert_eq!(caps.3, bank.r.capacity());
        assert_eq!(caps.4, bank.b1.capacity());
        assert_eq!(caps.5, bank.b2.capacity());
        assert_eq!(caps.6, bank.gain.capacity());
    }

    #[test]
    fn modal_forecast_extreme_coupling_matches_renderer_onsets() {
        use crate::life::sound::bank_forecast::struck_state;
        use crate::life::sound::control::{ControlRamp, ToneControlBlock};
        use crate::life::sound::modal_engine::{ModalEngine, ModalMode, ModeShape};

        let fs = 48_000.;
        let pitch = 220.;
        let mut mismatches = Vec::new();
        for (in_gain, impulse) in [(1e-30, 1.), (f32::MAX, f32::MIN_POSITIVE)] {
            let shape = ModeShape::Modal {
                modes: vec![
                    ModalMode {
                        ratio: 1.,
                        t60_s: 0.5,
                        gain: 0.125,
                        in_gain,
                    },
                    ModalMode {
                        ratio: 2.,
                        t60_s: 0.5,
                        gain: 0.125,
                        in_gain: 0.5,
                    },
                ],
            };
            let mut engine = ModalEngine::new(fs, shape.clone()).unwrap();
            engine.seed_modal_phases(11);
            let original = engine.bank_forecast(pitch, 37, Some(impulse)).unwrap();
            for (seed, first_sample) in [(11, 37), (99, 5037)] {
                let forecast = if seed == 11 {
                    original
                } else {
                    original.for_new_onset(first_sample, seed)
                };
                let mut actual = ModalEngine::new(fs, shape.clone()).unwrap();
                actual.seed_modal_phases(seed);
                let mut bank = ResonatorBank::new(fs, 2).unwrap();
                bank.set_modes_preserve_state(&[
                    ModeParams {
                        freq_hz: pitch,
                        t60_s: 0.5,
                        gain: 0.125,
                        in_gain,
                    },
                    ModeParams {
                        freq_hz: pitch * 2.,
                        t60_s: 0.5,
                        gain: 0.125,
                        in_gain: 0.5,
                    },
                ])
                .unwrap();
                bank.randomize_input_phase_from_seed(seed);
                // Skipped extreme lanes retain their coupling; the normal lane draws next.
                assert_eq!(bank.b1[0].to_bits(), in_gain.to_bits());
                assert_eq!(bank.b2[0].to_bits(), 0);
                assert_ne!(bank.b2[1], 0.);
                assert_eq!(forecast.first_sample, first_sample);
                assert_eq!(forecast.len, bank.active_len());
                for i in 0..bank.active_len() {
                    let expected =
                        struck_state([bank.r[i], bank.e[i]], [bank.b1[i], bank.b2[i]], impulse);
                    if forecast.lanes[i].state.map(f32::to_bits) != expected.map(f32::to_bits) {
                        mismatches.push((in_gain.to_bits(), seed, i));
                    }
                    assert_eq!(forecast.lanes[i].step, [bank.r[i], bank.e[i]]);
                    assert_eq!(forecast.lanes[i].gain, bank.gain[i]);
                }
                let expected_held = if in_gain == f32::MAX {
                    f32::INFINITY
                } else {
                    0.
                };
                if forecast.lanes[0].held.to_bits() != expected_held.to_bits() {
                    mismatches.push((in_gain.to_bits(), seed, usize::MAX));
                }
                assert_eq!(forecast.lanes[1].held, 0.5);
                let rendered = bank.process_sample(impulse);
                let mut output = [0.];
                actual.render_block(
                    &[impulse],
                    ToneControlBlock {
                        pitch_hz: ControlRamp {
                            start: pitch,
                            step: 0.,
                        },
                        amp: ControlRamp {
                            start: 1.,
                            step: 0.,
                        },
                    },
                    &mut output,
                );
                assert_eq!(output[0].to_bits(), rendered.to_bits());
                assert!(rendered.is_finite());
                let projected: f64 = (0..forecast.len)
                    .map(|i| forecast.lane_at(i, first_sample).unwrap()[1])
                    .sum();
                // Reuse the existing forecast waveform tolerance, not bit identity.
                if (projected - f64::from(rendered)).abs() >= 1e-4 {
                    mismatches.push((in_gain.to_bits(), seed, usize::MAX - 1));
                }
                eprintln!(
                    "EXTREME_FORECAST in_gain={in_gain:e} seed={seed} held={} coupling={:?} rendered={rendered:e} projected={projected:e}",
                    forecast.lanes[0].held,
                    [bank.b1[1], bank.b2[1]]
                );
            }
        }
        assert!(
            mismatches.is_empty(),
            "forecast/renderer mismatches: {mismatches:?}"
        );
    }

    #[test]
    fn randomize_input_phase_preserves_coupling_magnitude_and_is_deterministic() {
        let fs = 48_000.0;
        let modes = vec![
            ModeParams {
                freq_hz: 220.0,
                t60_s: 0.8,
                gain: 1.0,
                in_gain: 0.7,
            },
            ModeParams {
                freq_hz: 330.0,
                t60_s: 0.6,
                gain: 0.8,
                in_gain: 0.4,
            },
        ];

        let mut a = ResonatorBank::new(fs, 4).expect("bank a");
        let mut b = ResonatorBank::new(fs, 4).expect("bank b");
        a.set_modes(&modes).expect("modes a");
        b.set_modes(&modes).expect("modes b");

        let mag_before: Vec<f32> = (0..a.active_len())
            .map(|i| (a.b1[i] * a.b1[i] + a.b2[i] * a.b2[i]).sqrt())
            .collect();

        a.randomize_input_phase_from_seed(12345);
        b.randomize_input_phase_from_seed(12345);

        for (i, &mag0) in mag_before.iter().enumerate() {
            let maga = (a.b1[i] * a.b1[i] + a.b2[i] * a.b2[i]).sqrt();
            let magb = (b.b1[i] * b.b1[i] + b.b2[i] * b.b2[i]).sqrt();
            assert!((maga - mag0).abs() <= 1.0e-6);
            assert!((magb - mag0).abs() <= 1.0e-6);
            assert!((a.b1[i] - b.b1[i]).abs() <= 1.0e-6);
            assert!((a.b2[i] - b.b2[i]).abs() <= 1.0e-6);
        }
    }

    #[test]
    fn preserve_state_keeps_xy_for_overlapping_modes() {
        let mut bank = ResonatorBank::new(48_000.0, 8).unwrap();
        let modes_old: Vec<ModeParams> = (0..8)
            .map(|i| ModeParams {
                freq_hz: 110.0 + i as f32 * 10.0,
                t60_s: 0.2,
                gain: 1.0,
                in_gain: 1.0,
            })
            .collect();
        bank.set_modes(&modes_old).unwrap();
        for i in 0..8 {
            bank.x[i] = i as f32 + 0.5;
            bank.y[i] = -(i as f32) - 0.25;
        }

        let modes_new: Vec<ModeParams> = (0..6)
            .map(|i| ModeParams {
                freq_hz: 220.0 + i as f32 * 20.0,
                t60_s: 0.1,
                gain: 0.5,
                in_gain: 0.5,
            })
            .collect();
        bank.set_modes_preserve_state(&modes_new).unwrap();

        for i in 0..6 {
            assert_eq!(bank.x[i], i as f32 + 0.5);
            assert_eq!(bank.y[i], -(i as f32) - 0.25);
        }
    }

    #[test]
    fn preserve_state_initializes_new_modes() {
        let mut bank = ResonatorBank::new(48_000.0, 8).unwrap();
        let modes_old: Vec<ModeParams> = (0..4)
            .map(|i| ModeParams {
                freq_hz: 110.0 + i as f32 * 10.0,
                t60_s: 0.2,
                gain: 1.0,
                in_gain: 1.0,
            })
            .collect();
        bank.set_modes(&modes_old).unwrap();
        for i in 0..4 {
            bank.x[i] = (i + 1) as f32;
            bank.y[i] = -((i + 1) as f32);
        }

        let modes_new: Vec<ModeParams> = (0..8)
            .map(|i| ModeParams {
                freq_hz: 220.0 + i as f32 * 20.0,
                t60_s: 0.1,
                gain: 0.5,
                in_gain: 0.5,
            })
            .collect();
        bank.set_modes_preserve_state(&modes_new).unwrap();

        for i in 0..4 {
            assert_eq!(bank.x[i], (i + 1) as f32);
            assert_eq!(bank.y[i], -((i + 1) as f32));
        }
        for i in 4..8 {
            assert_eq!(bank.x[i], 0.0);
            assert_eq!(bank.y[i], 0.0);
        }
    }

    #[test]
    fn new_rejects_invalid_sample_rate() {
        assert_eq!(
            ResonatorBank::new(0.0, 1).unwrap_err(),
            SynthError::InvalidSampleRate
        );
        assert_eq!(
            ResonatorBank::new(-1.0, 1).unwrap_err(),
            SynthError::InvalidSampleRate
        );
    }

    #[test]
    fn magic_circle_matches_sine_formula() {
        use std::f32::consts::PI;

        let fs = 48_000.0;
        let freq = 440.0;
        let theta = 2.0 * PI * freq / fs;
        let e = 2.0 * (0.5 * theta).sin();
        let denom = (0.5 * theta).cos();

        let mut bank = ResonatorBank::new(fs, 8).unwrap();
        bank.active_len = 8;
        for i in 0..8 {
            bank.x[i] = 1.0;
            bank.y[i] = 0.0;
            bank.e[i] = e;
            bank.r[i] = 1.0;
            bank.b1[i] = 0.0;
            bank.b2[i] = 0.0;
            bank.gain[i] = if i == 0 { 1.0 } else { 0.0 };
        }

        for n in 1..=256 {
            let y = bank.process_sample(0.0);
            let expected = (n as f32 * theta).sin() / denom;
            let err = (y - expected).abs();
            assert!(err < 1.0e-6, "n={n} y={y} expected={expected}");
        }
    }

    #[test]
    fn default_matches_reference_with_tolerance() {
        let mut bank = ResonatorBank::new(48_000.0, 16).unwrap();
        let mut modes = Vec::with_capacity(10);
        for i in 0..10 {
            modes.push(ModeParams {
                freq_hz: 110.0 + i as f32 * 27.5,
                t60_s: 0.05 + i as f32 * 0.01,
                gain: 0.2 + i as f32 * 0.01,
                in_gain: 0.1 + i as f32 * 0.005,
            });
        }
        bank.set_modes(&modes).unwrap();

        let mut bank_ref = bank.clone();
        let mut bank_def = bank.clone();
        for i in 0..1024 {
            let mut u = (i as f32 * 0.01).sin();
            if i == 0 {
                u += 1.0;
            }
            if i % 127 == 0 {
                u += 0.25;
            }
            let y_ref = bank_ref.process_sample_ref(u);
            let y_def = bank_def.process_sample(u);
            assert_eq!(y_ref.to_bits(), y_def.to_bits(), "i={i}");
        }
    }

    #[test]
    fn flush_cadence_clears_decaying_modes_independently_of_block_size() {
        let modes = [
            ModeParams {
                freq_hz: 220.0,
                t60_s: 0.005,
                gain: 0.5,
                in_gain: 1.0,
            },
            ModeParams {
                freq_hz: 880.0,
                t60_s: 0.05,
                gain: 0.5,
                in_gain: 1.0,
            },
            ModeParams {
                freq_hz: 3520.0,
                t60_s: 0.2,
                gain: 0.5,
                in_gain: 1.0,
            },
        ];
        // A single 4096-sample hop (max legal hop) at minimum T60 = 5 ms must never
        // enter subnormals, and partitioning into 1 / 64 / 512 / 4096 blocks must match bits.
        let total = 4096 * 25;
        let mut bank = ResonatorBank::new(48_000.0, 4).unwrap();
        bank.set_modes(&modes).unwrap();
        let mut reference_out = Vec::with_capacity(total);
        for sample in 0..total {
            let u = if sample == 0 { 1.0 } else { 0.0 };
            let y = bank.process_sample(u);
            assert!(!y.is_subnormal(), "subnormal output at sample {sample}");
            for i in 0..bank.active_len {
                assert!(
                    !bank.x[i].is_subnormal(),
                    "subnormal x[{i}] at sample {sample}"
                );
                assert!(
                    !bank.y[i].is_subnormal(),
                    "subnormal y[{i}] at sample {sample}"
                );
            }
            reference_out.push(y.to_bits());
        }
        assert!(bank.x[..bank.active_len].iter().all(|&v| v == 0.0));
        assert!(bank.y[..bank.active_len].iter().all(|&v| v == 0.0));

        // Verify ModalEngine block-partition invariance across 1 / 64 / 512 / 4096 samples
        // and forecast agreement across the flush boundary.
        use crate::life::sound::control::{ControlRamp, ToneControlBlock};
        use crate::life::sound::modal_engine::{ModalEngine, ModalMode, ModeShape};
        let shape = ModeShape::Modal {
            modes: vec![
                ModalMode {
                    ratio: 1.0,
                    t60_s: 0.005,
                    gain: 0.5,
                    in_gain: 1.0,
                },
                ModalMode {
                    ratio: 2.0,
                    t60_s: 0.05,
                    gain: 0.5,
                    in_gain: 1.0,
                },
            ],
        };
        let len = 4096;
        let mut drive = vec![0.0_f32; len];
        drive[0] = 1.0;
        let ctrl = ToneControlBlock {
            pitch_hz: ControlRamp {
                start: 220.0,
                step: 0.0,
            },
            amp: ControlRamp {
                start: 1.0,
                step: 0.0,
            },
        };
        let mut baseline = vec![0.0_f32; len];
        let mut base_engine = ModalEngine::new(48_000.0, shape.clone()).unwrap();
        let forecast = base_engine.bank_forecast(220.0, 0, Some(1.0)).unwrap();
        base_engine.render_block(&drive, ctrl, &mut baseline);
        for chunk in [1usize, 64, 512] {
            let mut engine = ModalEngine::new(48_000.0, shape.clone()).unwrap();
            let mut partitioned = vec![0.0_f32; len];
            for start in (0..len).step_by(chunk) {
                let end = (start + chunk).min(len);
                engine.render_block(&drive[start..end], ctrl, &mut partitioned[start..end]);
            }
            assert_eq!(
                partitioned.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                baseline.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "block partition mismatch for chunk={chunk}"
            );
        }
        // Check forecast tolerance (1e-4) well past the 5 ms mode's flush boundary.
        for sample in [0usize, 64, 512, 1500, 3000, 4095] {
            let projected: f64 = (0..forecast.len)
                .map(|i| forecast.lane_at(i, sample as u64).unwrap()[1])
                .sum();
            assert!(
                (projected - f64::from(baseline[sample])).abs() < 1e-4,
                "forecast mismatch at sample {sample}: projected={projected} rendered={}",
                baseline[sample]
            );
        }
    }
}
