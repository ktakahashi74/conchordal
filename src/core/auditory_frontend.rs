//! Causal auditory filterbank, hop statistics, reassignment and loudness density.

#[cfg(any(test, feature = "research"))]
#[path = "auditory_frontend/body_probe.rs"]
mod body_probe;

use crate::core::landscape::LandscapeParams;
use crate::core::log2space::Log2Space;
use crate::core::roughness_kernel::erb_grid;
use crate::core::utils::a_weighting_gain_pow;
use fearless_simd::{Level, Simd, dispatch, prelude::*};
use rustfft::num_complex::Complex32;
use std::f32::consts::TAU;

#[cfg(any(test, feature = "research"))]
pub(crate) use body_probe::SpectralFrameView;

#[cfg(test)]
#[path = "auditory_frontend_test_support.rs"]
mod test_support;

#[cfg(test)]
pub(crate) use test_support::{
    ShadowFrontEnd, save_v3_witness, selected_test_active, with_selected_test_frontend,
};

#[path = "auditory_statistics.rs"]
mod statistics;

// Flush decayed filterbank states every 64 samples at -300 dBFS (1e-15). A state above the
// threshold decays so little in 64 samples that it and its squared energy/correlation terms
// stay above f32::MIN_POSITIVE, while the threshold is 24 orders below floor_density (1e-6).
const BANK_FLUSH_BLOCK: usize = 64;
const BANK_STATE_FLUSH: f32 = 1e-15;
const BANK_POWER_FLUSH: f32 = 1e-30;
// Flush subjective-intensity bins after deposition at 1e-28 (16 orders below
// roughness_ref_eps = 1e-12; harmonic_support's conflict gradient at this floor is
// O(1e-6) on a single bin). Because every surviving bin enters the next hop >= 1e-28,
// `*density *= leak` stays well above f32::MIN_POSITIVE before summation, and the single
// post-deposit cutoff bounds deviation from the unthresholded S6 recurrence by DENSITY_FLUSH.
// Under the production roughness and harmonicity kernels (min nonzero weight * du ~= 1.94e-8,
// gamma_root = 1), this eliminates sustained kernel subnormals during decay and playback.
const DENSITY_FLUSH: f32 = 1e-28;

fn erbn(f: f64) -> f64 {
    9.2645 * (1.0 + 0.00437 * f).ln()
}

fn inv_erbn(e: f64) -> f64 {
    ((e / 9.2645).exp() - 1.0) / 0.00437
}

pub(crate) fn validate_sample_rate(space: &Log2Space, sample_rate: u32) -> Result<(), String> {
    let highest = Bank::centers(space, 0.1875, 0.25)
        .next_back()
        .expect("auditory channels");
    if highest >= sample_rate as f32 / 2.0 {
        return Err(format!(
            "audio.sample_rate {sample_rate} Hz must put the auditory front end's highest channel ({highest:.3} Hz, including margin) below Nyquist"
        ));
    }
    Ok(())
}

// Every lane is one channel and shares nothing with its neighbors, so the width changes no
// result. Four lanes keep the whole filter loop in the sixteen registers of SIMD128.
#[cfg(target_arch = "wasm32")]
use fearless_simd::f32x4 as BankLanes;
#[cfg(not(target_arch = "wasm32"))]
use fearless_simd::f32x16 as BankLanes;
#[cfg(target_arch = "wasm32")]
const BANK_LANES: usize = 4;
#[cfg(not(target_arch = "wasm32"))]
const BANK_LANES: usize = 16;

/// Four stages `z[n] = p z[n - 1] + g u[n]` per channel, with `p = r e^(i theta)`. In a
/// frame that turns with the channel, `w[n] = e^(-i theta n) z[n]`, a stage is
/// `w[n] = r w[n - 1] + g u[n]`: two real filters. Only the input is turned, every sample,
/// and the states once per flush block. `|z|^2` is `|w|^2`, and the lag-one product of
/// `z` is the one of `w` turned by `theta`.
struct Turns {
    radius: [f32; BANK_LANES],
    /// `g^4 e^(-i theta n)` for `n = 1..=BANK_FLUSH_BLOCK`, real and imaginary parts. The
    /// input takes the gain of all four stages, so stage `k` holds `g^(3 - k)` times the
    /// state of a stage-by-stage gain.
    input: [[[f32; BANK_LANES]; 2]; BANK_FLUSH_BLOCK],
    inverse_gain: [f32; BANK_LANES],
    /// `BANK_STATE_FLUSH` at each stage's scale.
    flush: [[f32; BANK_LANES]; 4],
}

impl Turns {
    fn new(centers: &[f32], beta: f64, fs: f32) -> Self {
        let mut turns = Self {
            radius: [0.0; BANK_LANES],
            input: [[[0.0; BANK_LANES]; 2]; BANK_FLUSH_BLOCK],
            inverse_gain: [0.0; BANK_LANES],
            flush: [[0.0; BANK_LANES]; 4],
        };
        for (k, &f) in centers.iter().enumerate() {
            let (radius, phase) = pole(f, beta, fs);
            let gain = 1.0 - radius;
            turns.radius[k] = radius as f32;
            for (n, input) in turns.input.iter_mut().enumerate() {
                let (sin, cos) = (phase * (n + 1) as f64).sin_cos();
                input[0][k] = (gain.powi(4) * cos) as f32;
                input[1][k] = (-gain.powi(4) * sin) as f32;
            }
            turns.inverse_gain[k] = gain.powi(-4) as f32;
            for (stage, flush) in turns.flush.iter_mut().enumerate() {
                flush[k] = (f64::from(BANK_STATE_FLUSH) * gain.powi(3 - stage as i32)) as f32;
            }
        }
        turns
    }
}

/// Radius and angle of a channel's pole.
fn pole(center: f32, beta: f64, fs: f32) -> (f64, f64) {
    let (f, fs) = (f64::from(center), f64::from(fs));
    let width = beta * 1.0186 * (24.7 + f / 9.265);
    (
        (-std::f64::consts::TAU * width / fs).exp(),
        std::f64::consts::TAU * f / fs,
    )
}

/// A sample that drives the bank. Sound is real; tests also drive it with complex signals.
trait Drive: Copy {
    fn turned<S: Simd>(
        self,
        simd: S,
        turn: (BankLanes<S>, BankLanes<S>),
    ) -> (BankLanes<S>, BankLanes<S>);
}

impl Drive for f32 {
    #[inline(always)]
    fn turned<S: Simd>(
        self,
        simd: S,
        (re, im): (BankLanes<S>, BankLanes<S>),
    ) -> (BankLanes<S>, BankLanes<S>) {
        let x = BankLanes::splat(simd, self);
        (x * re, x * im)
    }
}

#[derive(Clone)]
struct Bank {
    pub centers: Vec<f32>,
    poles: Vec<Complex32>,
    gains: Vec<f32>,
    // One entry per `BANK_LANES` channels. Clones share it.
    turns: std::sync::Arc<[Turns]>,
    // Stage-major storage keeps channels contiguous for vectorization.
    state: [Vec<Complex32>; 4],
    pub energy: Vec<f32>,
    pub frequency: Vec<f32>,
    correlation: Vec<Complex32>,
    statistics: Option<statistics::StatisticsWindow>,
    fs: f32,
}

impl Bank {
    fn centers(
        space: &Log2Space,
        step_erb: f64,
        beta: f64,
    ) -> impl DoubleEndedIterator<Item = f32> {
        let anchor = erbn(1000.0);
        let first = ((erbn(f64::from(space.fmin)) - 1.5 * beta - anchor) / step_erb).ceil() as i32;
        let last = ((erbn(f64::from(space.fmax)) + 1.5 * beta - anchor) / step_erb).floor() as i32;
        (first..=last).map(move |k| inv_erbn(anchor + f64::from(k) * step_erb) as f32)
    }

    fn new(space: &Log2Space, fs: f32, step_erb: f64, beta: f64) -> Self {
        Self::with_centers(Self::centers(space, step_erb, beta).collect(), fs, beta)
    }

    fn with_centers(centers: Vec<f32>, fs: f32, beta: f64) -> Self {
        assert!(beta > 0.0 && beta <= 1.0);
        assert!(centers[0] > 0.0 && *centers.last().unwrap() < fs / 2.0);
        let (poles, gains): (Vec<_>, Vec<_>) = centers
            .iter()
            .map(|&f| {
                let (radius, phase) = pole(f, beta, fs);
                (
                    Complex32::new((radius * phase.cos()) as f32, (radius * phase.sin()) as f32),
                    (1.0 - radius) as f32,
                )
            })
            .unzip();
        let n = centers.len();
        Self {
            turns: centers
                .chunks(BANK_LANES)
                .map(|centers| Turns::new(centers, beta, fs))
                .collect(),
            centers,
            poles,
            gains,
            fs,
            state: std::array::from_fn(|_| vec![Complex32::default(); n]),
            energy: vec![0.0; n],
            frequency: vec![0.0; n],
            correlation: vec![Complex32::default(); n],
            statistics: None,
        }
    }

    fn read_hop(&mut self, input: &[impl Drive]) {
        self.read_boxcar(input);
        self.finish_boxcar(input.len());
    }

    fn read_boxcar(&mut self, input: &[impl Drive]) {
        assert!(!input.is_empty());
        dispatch!(Level::new(), simd => self.read_lanes(simd, input));
        if let Some(statistics) = &mut self.statistics {
            statistics.push(&mut self.energy, &mut self.correlation, input.len());
        }
    }

    fn finish_boxcar(&mut self, samples: usize) {
        for c in 0..self.centers.len() {
            self.frequency[c] = self.fs * self.correlation[c].arg() / TAU;
            let hops = self.statistics.as_ref().map_or(1, |s| s.counts[c]);
            self.energy[c] *= 2.0 / (samples * hops) as f32;
        }
    }

    /// Runs the hop for `BANK_LANES` channels at a time with all state in lanes. Every
    /// SIMD level returns the same bits.
    #[inline(always)]
    fn read_lanes<S: Simd>(&mut self, simd: S, input: &[impl Drive]) {
        let load = |lanes: &[f32; BANK_LANES]| BankLanes::load_array(simd, *lanes);
        let zero = BankLanes::splat(simd, 0.0);
        let power_flush = BankLanes::splat(simd, BANK_POWER_FLUSH);
        for (block, turns) in self.turns.iter().enumerate() {
            let start = block * BANK_LANES;
            let end = (start + BANK_LANES).min(self.centers.len());
            let radius = load(&turns.radius);
            let inverse_gain = load(&turns.inverse_gain);
            let mut s = [0, 1, 2, 3].map(|stage| {
                let (mut re, mut im) = ([0.0; BANK_LANES], [0.0; BANK_LANES]);
                for (k, z) in self.state[stage][start..end].iter().enumerate() {
                    (re[k], im[k]) = (z.re, z.im);
                }
                (load(&re), load(&im))
            });
            let (mut e, mut cr, mut ci) = (zero, zero, zero);
            for chunk in input.chunks(BANK_FLUSH_BLOCK) {
                for (x, [re, im]) in chunk.iter().zip(&turns.input) {
                    let (mut ur, mut ui) = x.turned(simd, (load(re), load(im)));
                    let (qr, qi) = s[3];
                    for (sr, si) in &mut s {
                        ur = radius * *sr + ur;
                        ui = radius * *si + ui;
                        (*sr, *si) = (ur, ui);
                    }
                    e += ur * ur + ui * ui;
                    cr += ur * qr + ui * qi;
                    ci += ui * qr - ur * qi;
                }
                // Back to the standing frame, by the conjugate of the last turn.
                let [re, im] = &turns.input[chunk.len() - 1];
                let (re, im) = (load(re) * inverse_gain, load(im) * inverse_gain);
                for ((sr, si), flush) in s.iter_mut().zip(&turns.flush) {
                    let (zr, zi) = (*sr * re + *si * im, *si * re - *sr * im);
                    let flush = load(flush);
                    let keep = zr.abs().simd_ge(flush) | zi.abs().simd_ge(flush);
                    (*sr, *si) = (keep.select(zr, zero), keep.select(zi, zero));
                }
            }
            let [re, im] = &turns.input[0];
            let (re, im) = (load(re) * inverse_gain, load(im) * inverse_gain);
            (cr, ci) = (cr * re + ci * im, ci * re - cr * im);
            e = e.simd_ge(power_flush).select(e, zero);
            let keep = cr.abs().simd_ge(power_flush) | ci.abs().simd_ge(power_flush);
            let correlation = (keep.select(cr, zero), keep.select(ci, zero));
            let store = |values: &mut [Complex32], (re, im): (BankLanes<S>, BankLanes<S>)| {
                let (re, im) = (re.to_array(), im.to_array());
                for (k, z) in values[start..end].iter_mut().enumerate() {
                    *z = Complex32::new(re[k], im[k]);
                }
            };
            for (stage, lanes) in self.state.iter_mut().zip(s) {
                store(stage, lanes);
            }
            store(&mut self.correlation, correlation);
            self.energy[start..end].copy_from_slice(&e.to_array()[..end - start]);
        }
    }

    fn gain_power(&self, channel: usize, unit: Complex32) -> f32 {
        let denominator = (unit - self.poles[channel]).norm_sqr();
        (self.gains[channel].powi(2) / denominator).powi(4)
    }

    fn clear(&mut self) {
        for stage in &mut self.state {
            stage.fill(Complex32::default());
        }
        self.energy.fill(0.0);
        self.correlation.fill(Complex32::default());
        self.frequency.fill(0.0);
        if let Some(statistics) = &mut self.statistics {
            statistics.clear();
        }
    }

    fn band_hop_counts(&self) -> &[usize] {
        &self
            .statistics
            .as_ref()
            .expect("selected front end has hop statistics")
            .counts
    }

    fn band_settling_samples(&self) -> Vec<usize> {
        use rustfft::num_complex::Complex64;
        self.poles
            .iter()
            .zip(&self.gains)
            .zip(&self.centers)
            .map(|((&pole, &gain), &hz)| {
                let pole = Complex64::new(f64::from(pole.re), f64::from(pole.im));
                let r = pole.norm();
                if r >= 1.0 {
                    return usize::MAX;
                }
                let g = f64::from(gain);
                let omega = std::f64::consts::TAU * f64::from(hz) / f64::from(self.fs);
                let positive = (g / (Complex64::from_polar(1.0, omega) - pole).norm()).powi(4);
                let negative = (g / (Complex64::from_polar(1.0, -omega) - pole).norm()).powi(4);
                // Bound the omitted impulse-response tail for every sine phase.
                // The lower steady amplitude also includes the negative-frequency image.
                let margin =
                    0.5 * (positive - negative).max(0.0) * (1.0 - 10.0_f64.powf(-1.0 / 20.0));
                if margin <= 0.0 {
                    return usize::MAX;
                }
                let tail = |samples: usize| {
                    let n = samples as f64;
                    let q = 1.0 - r;
                    (g / q).powi(4)
                        * r.powf(n)
                        * (1.0
                            + n * q
                            + n * (n + 1.0) * q * q / 2.0
                            + n * (n + 1.0) * (n + 2.0) * q * q * q / 6.0)
                };
                let mut hi = 1_usize;
                while tail(hi) > margin {
                    let Some(next) = hi.checked_mul(2) else {
                        return usize::MAX;
                    };
                    hi = next;
                }
                let mut lo = hi / 2;
                while lo + 1 < hi {
                    let mid = lo + (hi - lo) / 2;
                    if tail(mid) > margin {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                hi
            })
            .collect()
    }
}

#[derive(Clone)]
pub(crate) struct AuditoryFrontEnd {
    bank: Bank,
    reassignment: Reassignment,
    power: PowerProjection,
    pub density_scan: Vec<f32>,
    pub warmup_samples: usize,
    missing_samples: usize,
}

/// Places each channel's energy at its instantaneous frequency and divides out the bank's
/// summed squared response there, as the density deposit does. A real sine of amplitude
/// `A` then fills bins summing to `A^2/2` inside the bank's support; edges fade as the
/// density deposit's do.
#[derive(Clone)]
struct PowerProjection {
    first_log2: f32,
    step: f32,
    bins: usize,
    nyquist: f32,
    cover: Coverage,
}

impl PowerProjection {
    fn new(reassignment: &Reassignment, fs: f32) -> Self {
        let space = &reassignment.space;
        Self {
            first_log2: space.centers_log2[0],
            step: space.step(),
            bins: space.n_bins(),
            nyquist: fs / 2.0,
            cover: reassignment.cover.clone(),
        }
    }

    fn project(&self, bank: &Bank, out: &mut [f32]) {
        out.fill(0.0);
        let last = (self.bins - 1) as f32;
        for (&frequency, &energy) in bank.frequency.iter().zip(&bank.energy) {
            let f = frequency.clamp(1.0, self.nyquist - 1.0);
            let position = (f.log2() - self.first_log2) / self.step;
            let bin_pos = position.clamp(0.0, last);
            let lo = bin_pos.floor() as usize;
            let deposit = ChannelDeposit {
                position,
                lo,
                hi: (lo + 1).min(self.bins - 1),
                fraction: (bin_pos - lo as f32).clamp(0.0, 1.0),
                mass: 0.0,
            };
            let power = deposit.edge(self.bins) * energy / self.cover.at(f);
            for (i, weight) in deposit.linear_weights() {
                out[i] += weight * power;
            }
        }
    }
}

/// The bank and power projection of a front end, without reassignment or H/R: the
/// self-excluded resource power of a source that requests nothing else.
#[derive(Clone)]
pub(crate) struct PowerObserver {
    bank: Bank,
    power: PowerProjection,
    power_scan: Vec<f32>,
    warmup_samples: usize,
    missing_samples: usize,
}

impl PowerObserver {
    pub(crate) fn process(&mut self, pcm: &[f32]) {
        self.bank.read_hop(pcm);
        self.power.project(&self.bank, &mut self.power_scan);
        self.missing_samples = self.missing_samples.saturating_sub(pcm.len());
    }

    /// `None` until a full analysis window has passed since birth or the last reset.
    pub(crate) fn power(&self) -> Option<&[f32]> {
        (self.missing_samples == 0).then_some(&self.power_scan)
    }

    pub(crate) fn reset(&mut self) {
        self.bank.clear();
        self.power_scan.fill(0.0);
        self.missing_samples = self.warmup_samples;
    }
}

/// One full-width auditory filter per critical band. The front end's narrow channels
/// resolve partials. These resolve time, at a fifth of the cost.
#[derive(Clone)]
pub(crate) struct CriticalBands(Bank);

impl CriticalBands {
    const RANGE_HZ: std::ops::RangeInclusive<f64> = 30.0..=8000.0;

    pub(crate) fn new(fs: f32) -> Self {
        // A low sample rate keeps the bands whose upper neighbor is below Nyquist.
        let top = erbn(*Self::RANGE_HZ.end()).min(erbn(f64::from(fs) / 2.0) - 1.0);
        let anchor = erbn(1000.0);
        let first = (erbn(*Self::RANGE_HZ.start()) - anchor).ceil() as i32;
        let last = (top - anchor).floor() as i32;
        let centers = (first..=last)
            .map(|k| inv_erbn(anchor + f64::from(k)) as f32)
            .collect();
        Self(Bank::with_centers(centers, fs, 1.0))
    }

    pub(crate) fn len(&self) -> usize {
        self.0.centers.len()
    }

    /// Mean-square power of every band over `pcm`.
    pub(crate) fn process(&mut self, pcm: &[f32]) -> &[f32] {
        self.0.read_hop(pcm);
        &self.0.energy
    }

    pub(crate) fn reset(&mut self) {
        self.0.clear();
    }
}

impl AuditoryFrontEnd {
    pub(crate) fn band_hop_counts(&self) -> &[usize] {
        self.bank.band_hop_counts()
    }

    pub(crate) fn band_energy(&self) -> (&[f32], &[f32]) {
        (&self.bank.centers, &self.bank.energy)
    }

    pub(crate) fn band_settling_samples(&self) -> Vec<usize> {
        self.bank.band_settling_samples()
    }

    /// Physical mean-square power per Log2Space bin from the last hop's channel
    /// energies. Allocation-free; one coverage lookup and log per channel.
    pub(crate) fn linear_power_scan(&self, out: &mut [f32]) {
        self.reassignment
            .space
            .assert_scan_len_named(out, "linear_power_scan");
        self.power.project(&self.bank, out);
    }

    /// A full analysis window has passed since construction or the last reset.
    pub(crate) fn ready(&self) -> bool {
        self.missing_samples == 0
    }

    /// Continue this front end's bank history as a power-only observer.
    pub(crate) fn power_observer(&self) -> PowerObserver {
        PowerObserver {
            bank: self.bank.clone(),
            power: self.power.clone(),
            power_scan: vec![0.0; self.reassignment.space.n_bins()],
            warmup_samples: self.warmup_samples,
            missing_samples: self.missing_samples,
        }
    }

    pub(crate) fn selected(space: Log2Space, fs: f32, hop: usize, window: usize) -> Self {
        let mut front = Self::configured(space, fs, 0.25, window);
        front
            .reassignment
            .configure_statistics(&mut front.bank, hop, true);
        front
    }

    fn configured(space: Log2Space, fs: f32, beta: f64, window: usize) -> Self {
        let step = bank_step(beta);
        let bank = Bank::new(&space, fs, step, beta);
        let density_scan = vec![0.0; space.n_bins()];
        let reassignment = Reassignment::new(space, &bank);
        let power = PowerProjection::new(&reassignment, fs);
        Self {
            bank,
            reassignment,
            power,
            density_scan,
            warmup_samples: window,
            missing_samples: 0,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.bank.clear();
        self.density_scan.fill(0.0);
        self.reassignment.deposit_power.fill(0.0);
        self.missing_samples = self.warmup_samples;
    }

    pub(crate) fn process(&mut self, pcm: &[f32], params: &LandscapeParams) -> bool {
        self.process_body_gap(pcm, 1, params)
    }

    pub(crate) fn process_body_gap(
        &mut self,
        pcm: &[f32],
        gap: usize,
        params: &LandscapeParams,
    ) -> bool {
        assert!(gap > 0);
        assert_eq!(self.bank.fs, params.fs);
        self.reassignment
            .space
            .assert_scan_len_named(&self.density_scan, "subjective_intensity_scan");
        self.bank.read_hop(pcm);
        let leak = self.reassignment.prepare(
            &self.bank,
            &mut self.density_scan,
            params,
            pcm.len(),
            pcm.len() as f32 * gap as f32 / params.fs,
        );
        assert!(
            self.reassignment.erb_context.is_some(),
            "selected ERB context"
        );
        for c in 0..self.bank.centers.len() {
            let raw_frequency = self.bank.frequency[c];
            let f = raw_frequency.clamp(1.0, self.bank.fs / 2.0 - 1.0);
            let d = self.reassignment.deposit_power[c];
            let local = self.reassignment.local_power[c].max(d);
            let (deposit, _) =
                self.reassignment
                    .channel_deposit(raw_frequency, f, d, local, params);
            let edge = deposit.edge(self.reassignment.du.len());
            for (i, weight) in deposit.linear_weights() {
                self.density_scan[i] +=
                    (1.0 - leak) * edge * weight * deposit.mass / self.reassignment.du[i];
            }
        }
        for density in &mut self.density_scan {
            *density = if *density >= DENSITY_FLUSH {
                *density
            } else {
                0.0
            };
        }
        self.missing_samples = self.missing_samples.saturating_sub(pcm.len());
        self.missing_samples == 0
    }
}

fn bank_step(beta: f64) -> f64 {
    0.25_f64.min(0.75 * beta)
}

#[derive(Clone)]
struct Reassignment {
    space: Log2Space,
    du: Vec<f32>,
    deposit_power: Vec<f32>,
    // Critical-band context power per channel, batched before the deposit loop.
    local_power: Vec<f32>,
    erb_context: Option<statistics::ErbContext>,
    cover: Coverage,
}

/// The bank's summed squared response, tabulated on a uniform ERB-number grid.
#[derive(Clone)]
struct Coverage {
    table: std::sync::Arc<[f32]>,
    first: f64,
    step: f64,
}

impl Coverage {
    fn at(&self, f: f32) -> f32 {
        let pos = ((erbn(f64::from(f)) - self.first) / self.step)
            .clamp(0.0, (self.table.len() - 1) as f64);
        let lo = (pos.floor() as usize).min(self.table.len() - 2);
        let w = (pos - lo as f64) as f32;
        (1.0 - w) * self.table[lo] + w * self.table[lo + 1]
    }
}

impl Reassignment {
    fn new(space: Log2Space, bank: &Bank) -> Self {
        let fs = bank.fs;
        let cover_first = erbn(1.0);
        // The table is shared by cloned histories; only construction sums over C.
        let cover_step = 1.0 / 128.0;
        let count =
            ((erbn(f64::from(fs / 2.0 - 1.0)) - cover_first) / cover_step).ceil() as usize + 1;
        let cover = (0..count)
            .map(|i| {
                let f = inv_erbn(cover_first + i as f64 * cover_step) as f32;
                let unit = Complex32::from_polar(1.0, TAU * f / fs);
                (0..bank.centers.len())
                    .map(|c| bank.gain_power(c, unit))
                    .sum()
            })
            .collect::<Vec<f32>>()
            .into();
        let channels = bank.centers.len();
        Self {
            du: erb_grid(&space).1,
            space,
            deposit_power: vec![0.0; channels],
            local_power: vec![0.0; channels],
            erb_context: None,
            cover: Coverage {
                table: cover,
                first: cover_first,
                step: cover_step,
            },
        }
    }

    fn configure_statistics(&mut self, bank: &mut Bank, hop: usize, erb_context: bool) {
        bank.statistics = Some(statistics::StatisticsWindow::new(
            &bank.centers,
            bank.fs,
            hop,
        ));
        let channels = bank.centers.len();
        self.erb_context = erb_context.then(|| statistics::ErbContext::new(bank.fs, channels));
    }

    fn coverage(&self, f: f32) -> f32 {
        self.cover.at(f)
    }

    fn prepare(
        &mut self,
        bank: &Bank,
        density_scan: &mut [f32],
        params: &LandscapeParams,
        samples: usize,
        dt: f32,
    ) -> f32 {
        let leak = (-dt / (params.tau_ms.max(1.0) * 1e-3)).exp();
        for density in density_scan {
            *density *= leak;
        }
        for c in 0..bank.centers.len() {
            let f = bank.frequency[c].clamp(1.0, bank.fs / 2.0 - 1.0);
            let hops = bank.statistics.as_ref().map_or(1, |s| s.counts[c]);
            let power =
                2.0 * bank.correlation[c].norm() / (samples * hops) as f32 / self.coverage(f);
            self.deposit_power[c] = if power >= BANK_POWER_FLUSH {
                power
            } else {
                0.0
            };
        }
        if let Some(context) = &mut self.erb_context {
            context.powers_into(&bank.frequency, &self.deposit_power, &mut self.local_power);
        }
        leak
    }

    #[inline]
    fn channel_deposit(
        &self,
        raw_frequency: f32,
        f: f32,
        d: f32,
        local: f32,
        params: &LandscapeParams,
    ) -> (ChannelDeposit, f32) {
        // Same power-per-ERB floor as `PeakExtractConfig::power_default`.
        let floor_density = 1e-6;
        let position = if raw_frequency > 0.0 {
            (raw_frequency.log2() - self.space.centers_log2[0]) / self.space.step()
        } else {
            f32::NEG_INFINITY
        };
        let bin_pos = position.clamp(0.0, (self.du.len() - 1) as f32);
        let lo = bin_pos.floor() as usize;
        let hi = (lo + 1).min(self.du.len() - 1);
        let fraction = (bin_pos - lo as f32).clamp(0.0, 1.0);
        let width = (1.0 - fraction) * self.du[lo] + fraction * self.du[hi];
        // The gate uses P_cb density, independently of deposit splitting.
        let rho = local / width;
        let gamma = if rho > 0.0 {
            (1.0 - floor_density / rho).max(0.0)
        } else {
            0.0
        };
        let kept = gamma * d;
        let mass = if local > 0.0 {
            gamma * d / local
                * (a_weighting_gain_pow(f) * local / params.ref_power.max(1e-12))
                    .powf(params.loudness_exp.max(0.01))
        } else {
            0.0
        };
        debug_assert!(kept.is_finite() && mass.is_finite());
        (
            ChannelDeposit {
                position,
                lo,
                hi,
                fraction,
                mass,
            },
            kept,
        )
    }
}

struct ChannelDeposit {
    position: f32,
    lo: usize,
    hi: usize,
    fraction: f32,
    mass: f32,
}

impl ChannelDeposit {
    #[inline]
    fn edge(&self, bins: usize) -> f32 {
        let position = self.position;
        if position < 0.0 {
            (1.0 + position).max(0.0)
        } else if position > (bins - 1) as f32 {
            (bins as f32 - position).max(0.0)
        } else {
            1.0
        }
    }

    #[inline]
    fn linear_weights(&self) -> [(usize, f32); 2] {
        [(self.lo, 1.0 - self.fraction), (self.hi, self.fraction)]
    }
}

#[cfg(test)]
#[path = "auditory_shadow_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "resource_power_tests.rs"]
mod resource_power_tests;
