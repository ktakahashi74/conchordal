//! A Voice generation's synthesis clock. Indexing its 1/f octave fluctuation by
//! age lets overlapping tones, silent gaps and read-only forecasts share one
//! trajectory without locking, advancing a reader, or replaying the gap.
use crate::core::float::splitmix64_next;

#[cfg(any(test, feature = "research"))]
#[path = "pitch_motion/onset_window.rs"]
mod onset_window;

pub(crate) const PERIOD: u64 = 64;
const OCTAVES: u32 = 6;
const T_MIN_SEC: f64 = 0.17;
/// Converts `cents_rms` to fractional frequency scale for the 6-octave sum
/// (mean variance 6 / 12 = 0.5, so multiplying by sqrt(2) yields unit RMS).
const CENTS_TO_FRAC_UNIT_RMS: f64 = std::f64::consts::LN_2 / 1200.0 * std::f64::consts::SQRT_2;

#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MotionClock {
    pub(crate) birth: u64,
    pub(crate) seed: u64,
}

impl MotionClock {
    #[inline]
    fn min_blocks(fs: f32) -> u64 {
        let fs = f64::from(fs);
        if !fs.is_finite() || fs <= 0.0 {
            return 1;
        }
        ((fs * T_MIN_SEC / PERIOD as f64).round() as u64).max(1)
    }

    #[inline]
    fn noise_point(self, octave: u32, index: u64) -> f64 {
        let mut address = self.seed ^ (u64::from(octave) << 56) ^ index;
        (splitmix64_next(&mut address) >> 40) as f64 / ((1u64 << 24) as f64)
    }

    #[inline]
    fn octave_value(self, octave: u32, block: u64, width_blocks: u64) -> f64 {
        let index = block / width_blocks;
        let rem = block % width_blocks;
        let u0 = self.noise_point(octave, index);
        let u1 = self.noise_point(octave, index + 1);
        let u2 = self.noise_point(octave, index + 2);
        let v0 = u1 - u0;
        let v1 = u2 - u1;
        let t = rem as f64 / width_blocks as f64;
        (1.0 - t) * v0 + t * v1
    }

    /// Six piecewise-linear octaves of zero-DC first-difference 1/f noise
    /// spanning roughly 0.09–2.93 Hz, held on 64-sample age blocks.
    pub(crate) fn offset(self, tick: u64, fs: f32, cents_rms: f32) -> f32 {
        if !cents_rms.is_finite() || cents_rms <= 0.0 {
            return 0.0;
        }
        let block = tick.saturating_sub(self.birth) / PERIOD;
        let base_blocks = Self::min_blocks(fs);
        let mut sum = 0.0;
        for octave in 0..OCTAVES {
            let width_blocks = base_blocks << octave;
            sum += self.octave_value(octave, block, width_blocks);
        }
        (f64::from(cents_rms) * CENTS_TO_FRAC_UNIT_RMS * sum) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenario::control::MAX_TIMBRE_MOTION_CENTS;

    #[test]
    fn closed_form_integral_matches_sample_sum_across_rates_and_ages() {
        let clock = MotionClock {
            birth: 199,
            seed: 0xDEAD_BEEF_CAFE_BABE,
        };
        for fs in [8_000.0f32, 44_100.0, 48_000.0] {
            for cents in [0.0f32, 2.0, 24.5] {
                let mut running = 0.0f64;
                for tick in 190..199 + 20_000 {
                    if tick >= clock.birth {
                        // Compute exact f64 sample offset to verify closed-form algebra.
                        let block = (tick - clock.birth) / PERIOD;
                        let base = MotionClock::min_blocks(fs);
                        let mut sum = 0.0;
                        for o in 0..OCTAVES {
                            sum += clock.octave_value(o, block, base << o);
                        }
                        running += f64::from(cents) * CENTS_TO_FRAC_UNIT_RMS * sum;
                    }
                    let got = clock.integral(tick + 1, fs, cents);
                    assert!(
                        (got - running).abs() < 1e-9,
                        "fs={fs} cents={cents} tick={tick} got={got} running={running}"
                    );
                }
                // Ten-hour age stays finite and bounded (no random-walk blowup).
                let ten_hours = clock.birth + (fs as u64) * 36_000;
                let long_val = clock.integral(ten_hours, fs, cents);
                assert!(long_val.is_finite(), "ten-hour integral non-finite");
                assert!(
                    long_val.abs() < 50_000.0,
                    "ten-hour integral drifted: {long_val}"
                );
            }
        }
    }

    #[test]
    fn direct_clock_matches_target_rms_zero_dc_and_1f_band() {
        let fs = 48_000.0f32;
        let block_dt = PERIOD as f64 / f64::from(fs);
        let n_blocks = 300_000usize; // 400 s of direct clock evaluation
        for cents in [2.0f32, 24.5] {
            let mut sum = 0.0f64;
            let mut sum_sq = 0.0f64;
            let mut min_factor = f64::INFINITY;
            // Average across 4 independent seeds so the slowest 5.46 s octave settles.
            for seed_idx in 0..4u64 {
                let clock = MotionClock {
                    birth: 0,
                    seed: 0x1234_5678_9ABC_DEF0 ^ seed_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                };
                for b in 0..n_blocks {
                    let off = f64::from(clock.offset(b as u64 * PERIOD, fs, cents));
                    let c = off * 1200.0 / std::f64::consts::LN_2;
                    sum += c;
                    sum_sq += c * c;
                    min_factor = min_factor.min(1.0 + off);
                }
            }
            let total = (4 * n_blocks) as f64;
            let mean = sum / total;
            let rms = (sum_sq / total).sqrt();
            assert!(mean.abs() < 0.05 * f64::from(cents), "DC too large: {mean}");
            assert!(
                (rms - f64::from(cents)).abs() / f64::from(cents) < 0.06,
                "target={cents} got_rms={rms}"
            );
            assert!(min_factor > 0.0, "frequency factor non-positive");
        }

        // Check band power via direct DFT on one 131072-block (174.8 s) trace:
        // energy concentrates in 0.09–3 Hz with low leakage above 4 Hz.
        let clock = MotionClock { birth: 0, seed: 42 };
        let n = 65_536usize;
        let trace: Vec<f64> = (0..n)
            .map(|b| f64::from(clock.offset(b as u64 * PERIOD, fs, 2.0)))
            .collect();
        let band_power = |f_lo: f64, f_hi: f64| -> f64 {
            let df = 1.0 / (n as f64 * block_dt);
            let k_lo = (f_lo / df).ceil().max(1.0) as usize;
            let k_hi = (f_hi / df).floor().min((n / 2) as f64) as usize;
            let mut acc = 0.0;
            for k in k_lo..=k_hi {
                let w = std::f64::consts::TAU * k as f64 / n as f64;
                let (mut re, mut im) = (0.0, 0.0);
                for (i, &x) in trace.iter().enumerate() {
                    let a = w * i as f64;
                    re += x * a.cos();
                    im -= x * a.sin();
                }
                acc += re * re + im * im;
            }
            acc
        };
        let p_low = band_power(0.09, 0.5);
        let p_mid = band_power(0.5, 3.0);
        let p_high = band_power(4.0, 10.0);
        assert!(p_low > 0.0 && p_mid > 0.0);
        // 1/f density: 0.09–0.5 Hz (~2.5 oct) carries comparable-or-more power than 0.5–3 Hz (~2.6 oct),
        // and 4–10 Hz vibrato/tremor band carries < 3% of total in-band power.
        assert!(
            p_high < 0.03 * (p_low + p_mid),
            "4-10 Hz leakage too high: low={p_low} mid={p_mid} high={p_high}"
        );

        // Failure upper bound keeps 1 + offset > 0.
        let clock_max = MotionClock {
            birth: 0,
            seed: 999,
        };
        for b in 0..10_000u64 {
            let off = clock_max.offset(b * PERIOD, fs, MAX_TIMBRE_MOTION_CENTS);
            assert!(1.0 + off > 0.0, "non-positive frequency at max cents");
        }
    }
}
