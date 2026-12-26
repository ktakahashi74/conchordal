//! Hop boxcars and bounded critical-band power queries.
use super::*;
use fearless_simd::f32x8;
use rustfft::num_complex::Complex64;

#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct HopSum {
    energy: f32,
    correlation: Complex32,
}

#[derive(Clone)]
pub(super) struct StatisticsWindow {
    pub counts: Vec<usize>,
    offsets: Vec<usize>,
    cursors: Vec<usize>,
    ring: Vec<HopSum>,
    samples: usize,
}

impl StatisticsWindow {
    pub fn new(centers: &[f32], fs: f32, samples: usize) -> Self {
        let counts: Vec<_> = centers
            .iter()
            .map(|&f| {
                (f64::from(fs) / (samples as f64 * 0.75 * (24.7 + f64::from(f) / 9.265)))
                    .ceil()
                    .max(1.0) as usize
            })
            .collect();
        let mut offsets = Vec::with_capacity(counts.len());
        let mut total = 0;
        for &n in &counts {
            offsets.push(total);
            total += n;
        }
        Self {
            cursors: vec![0; counts.len()],
            counts,
            offsets,
            ring: vec![HopSum::default(); total],
            samples,
        }
    }

    pub fn push(&mut self, energy: &mut [f32], correlation: &mut [Complex32], samples: usize) {
        assert_eq!(
            samples, self.samples,
            "boxcar requires the registered hop geometry"
        );
        for c in 0..self.counts.len() {
            self.ring[self.offsets[c] + self.cursors[c]] = HopSum {
                energy: energy[c],
                correlation: correlation[c],
            };
            self.cursors[c] = (self.cursors[c] + 1) % self.counts[c];
            let mut e = 0.0_f64;
            let mut s = Complex64::default();
            for value in &self.ring[self.offsets[c]..self.offsets[c] + self.counts[c]] {
                e += f64::from(value.energy);
                s += Complex64::new(
                    f64::from(value.correlation.re),
                    f64::from(value.correlation.im),
                );
            }
            energy[c] = e as f32;
            correlation[c] = Complex32::new(s.re as f32, s.im as f32);
        }
    }

    pub fn clear(&mut self) {
        self.ring.fill(HopSum::default());
        self.cursors.fill(0);
    }
}

/// The critical-band power around each deposit: every deposit within four ERB-number units
/// of it, weighted by the fourth-order response (1 + q^2)^-4 of the filter centered there.
#[derive(Clone)]
pub(super) struct ErbContext {
    top: f32,
    // Channels by ascending frequency, with their deposits. Frequencies barely move between
    // hops, so the order of the last hop is nearly the next one. Zero deposits pad the
    // last vector.
    order: Vec<usize>,
    frequency: Vec<f32>,
    power: Vec<f32>,
}

impl ErbContext {
    const LANES: usize = 8;

    pub fn new(fs: f32, channels: usize) -> Self {
        Self {
            top: fs / 2.0 - 1.0,
            order: (0..channels).collect(),
            frequency: vec![0.0; channels + Self::LANES],
            power: vec![0.0; channels + Self::LANES],
        }
    }

    /// A channel without a deposit gets no power.
    pub fn powers_into(&mut self, frequencies: &[f32], power: &[f32], out: &mut [f32]) {
        self.sort(frequencies, power);
        dispatch!(Level::new(), simd => self.powers_lanes(simd, out));
    }

    fn sort(&mut self, frequencies: &[f32], power: &[f32]) {
        assert_eq!(frequencies.len(), self.order.len());
        // Ties go by channel, so the result does not depend on earlier hops.
        let key = |c: usize| (frequencies[c].clamp(1.0, self.top), c);
        for i in 1..self.order.len() {
            let channel = self.order[i];
            let mut j = i;
            while j > 0 && key(channel) < key(self.order[j - 1]) {
                self.order[j] = self.order[j - 1];
                j -= 1;
            }
            self.order[j] = channel;
        }
        for (i, &c) in self.order.iter().enumerate() {
            self.frequency[i] = key(c).0;
            self.power[i] = power[c];
        }
    }

    /// Every SIMD level returns the same bits.
    #[inline(always)]
    pub(super) fn powers_lanes<S: Simd>(&self, simd: S, out: &mut [f32]) {
        let load = |values: &[f32], j: usize| f32x8::from_slice(simd, &values[j..j + Self::LANES]);
        // `erbn` is a logarithm of 1 + 0.00437 f, so a step of four units scales that term.
        let origin = (1.0 / 0.00437_f64) as f32;
        let span = (4.0 / 9.2645_f64).exp() as f32;
        let (mut first, mut end) = (0, 0);
        for (i, &channel) in self.order.iter().enumerate() {
            let f = self.frequency[i];
            while self.frequency[first] < (f + origin) / span - origin {
                first += 1;
            }
            while end < self.order.len() && self.frequency[end] <= (f + origin) * span - origin {
                end += 1;
            }
            out[channel] = 0.0;
            if self.power[i] == 0.0 {
                continue;
            }
            let center = f32x8::splat(simd, f);
            let inverse_b = f32x8::splat(simd, 1.0 / (1.0186 * (24.7 + f / 9.265)));
            let one = f32x8::splat(simd, 1.0);
            let mut sum = f32x8::splat(simd, 0.0);
            // The last vector may reach past the four units, which only adds true terms.
            for j in (first..end).step_by(Self::LANES) {
                let q = (load(&self.frequency, j) - center) * inverse_b;
                let r = one + q * q;
                let r2 = r * r;
                sum += load(&self.power, j) / (r2 * r2);
            }
            out[channel] = sum.to_array().iter().sum();
        }
    }

    #[cfg(test)]
    pub fn omitted_weight_bound(frequency: f32) -> f64 {
        let f = f64::from(frequency);
        let b = 1.0186 * (24.7 + f / 9.265);
        let lower = inv_erbn(erbn(f) - 4.0);
        (1.0 + ((lower - f) / b).powi(2)).powi(-4)
    }
}

#[cfg(test)]
#[test]
fn erb_context_matches_direct_sum_and_isolated_power() {
    let mut context = ErbContext::new(48000.0, 137);
    let frequencies: Vec<_> = (0..137)
        .map(|i| inv_erbn(erbn(1.0) + i as f64 / 136.0 * (erbn(23999.0) - erbn(1.0))) as f32)
        .collect();
    let power: Vec<_> = (0..137).map(|i| 0.01 / (1 + i % 7) as f32).collect();
    let mut out = [0.0; 137];
    context.powers_into(&frequencies, &power, &mut out);
    let total = power.iter().map(|&d| f64::from(d)).sum::<f64>();
    let mut maximum = 0.0_f64;
    for (&x, &actual) in frequencies.iter().zip(&out) {
        let b = 1.0186 * (24.7 + f64::from(x) / 9.265);
        let exact = frequencies
            .iter()
            .zip(&power)
            .map(|(&y, &d)| {
                f64::from(d) * (1.0 + ((f64::from(y) - f64::from(x)) / b).powi(2)).powi(-4)
            })
            .sum::<f64>();
        let error = (f64::from(actual) - exact).abs();
        maximum = maximum.max(error / total);
        // f32 rounding of the sum, and the analytic tail bound of the omitted deposits.
        assert!(
            error / total <= ErbContext::omitted_weight_bound(x) + 2.0 * f64::from(f32::EPSILON)
        );
    }
    for f in [55.0, 110.0, 1000.0, 8000.0] {
        let mut out = [0.0; 5];
        ErbContext::new(48000.0, 5).powers_into(&[f; 5], &[0.001; 5], &mut out);
        assert!(
            out.iter()
                .all(|p| (p / 0.005 - 1.0).abs() <= 2.0 * f32::EPSILON),
            "isolated component power"
        );
    }
    println!("AUD_M1_ERB_CONTEXT direct_sum_max_error_over_total_power={maximum}");
}

#[cfg(test)]
#[test]
fn boxcar_matches_explicit_hop_history_and_body_skip() {
    let (params, geometry) = super::tests::prototype_core(false);
    for beta in [0.25, 1.0 / 3.0] {
        for erb in [false, true] {
            let plain = ShadowFrontEnd::new(
                geometry.space.clone(),
                params.fs,
                beta,
                false,
                geometry.window,
            );
            let mut every = plain.clone().with_statistics(geometry.hop, erb);
            let counts = every.bank.statistics.as_ref().unwrap().counts.clone();
            let mut raw = plain;
            let mut sparse = every.clone();
            let mut history = Vec::new();
            for frame in 0..24 {
                let pcm: Vec<_> = (0..geometry.hop)
                    .map(|i| {
                        let t = (frame * geometry.hop + i) as f64 / f64::from(params.fs);
                        (0.1 * (std::f64::consts::TAU * 110.0 * t).cos()
                            + 0.05 * (std::f64::consts::TAU * 150.0 * t + 0.7).cos())
                            as f32
                    })
                    .collect();
                raw.process(&pcm, &params);
                every.process(&pcm, &params);
                history.push((raw.bank.energy.clone(), raw.bank.correlation.clone()));
                for (c, &count) in counts.iter().enumerate() {
                    let first = history.len().saturating_sub(count);
                    let e = history[first..]
                        .iter()
                        .map(|h| f64::from(h.0[c]) * (geometry.hop as f64 / 2.0))
                        .sum::<f64>() as f32;
                    let s = history[first..]
                        .iter()
                        .map(|h| Complex64::new(f64::from(h.1[c].re), f64::from(h.1[c].im)))
                        .sum::<Complex64>();
                    // Normalizing raw hop means and summing raw energy differ only
                    // by the documented f32 scaling of each stored hop.
                    let expected = e * 2.0 / (geometry.hop * count) as f32;
                    assert!(
                        (every.bank.energy[c] - expected).abs()
                            <= 4.0 * f32::EPSILON * expected.abs().max(f32::MIN_POSITIVE)
                    );
                    assert_eq!(
                        every.bank.correlation[c],
                        Complex32::new(s.re as f32, s.im as f32)
                    );
                }
                if frame % 4 == 3 {
                    sparse.process_body_gap(&pcm, 4, &params);
                    assert_eq!(every.bank.state, sparse.bank.state);
                    assert_eq!(
                        every.bank.statistics.as_ref().unwrap().ring,
                        sparse.bank.statistics.as_ref().unwrap().ring
                    );
                    assert_eq!(every.bank.correlation, sparse.bank.correlation);
                    assert_eq!(every.channel_power, sparse.channel_power);
                    assert_eq!(every.channel_mass, sparse.channel_mass);
                } else {
                    sparse.skip(&pcm);
                }
            }
            let mut clone = every.clone();
            let silence = vec![0.0; geometry.hop];
            every.process(&silence, &params);
            clone.process(&silence, &params);
            assert_eq!(every.density_scan, clone.density_scan);
            clone.reset();
            assert!(
                clone
                    .bank
                    .statistics
                    .as_ref()
                    .unwrap()
                    .ring
                    .iter()
                    .all(|h| *h == HopSum::default())
            );
            assert!(!clone.process(&silence, &params));
        }
    }
}
