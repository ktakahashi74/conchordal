//! Tuning by ear: a Voice that takes a pitch for consonance lands on the partials already
//! sounding, at birth and at every later move.
//!
//! The Consonance Field tells which interval to take but not its last few cents. It is sampled
//! every 12.5 cents, and partials that share an auditory band move its peaks by up to about
//! 3 cents, so a finer grid would not help. An interval read from it misses its simple ratio,
//! and partials meant to coincide beat at a few Hz. Beats are heard over time, so the partials
//! are read here from a stretch of the waveform.
use super::sound::{BodyKind, BodySnapshot};
use crate::core::mode_pattern::DEFAULT_MODE_COUNT;
use realfft::{RealFftPlanner, RealToComplex};
use std::f32::consts::TAU;
use std::sync::{Arc, Mutex, PoisonError};

/// Length of the stretch: about one entry interval at the fastest shared beat (3 Hz), so the
/// Voices already sounding are mostly steady within it.
const LISTEN_SEC: f32 = 1.0 / 3.0;
/// Quietest partial that counts, relative to the strongest (-40 dB). It keeps spectral leakage
/// from standing in for a partial where nothing sounds.
const QUIETEST: f32 = 0.01;

/// How one Voice listens when it takes a pitch: the shared sound and its own partials.
#[derive(Clone)]
pub(crate) struct Ear {
    sound: Arc<Mutex<RecentSound>>,
    ratios: Arc<[f32]>,
}

impl std::fmt::Debug for Ear {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ear").field("ratios", &self.ratios).finish()
    }
}

impl Ear {
    pub(crate) fn new(sound: &Arc<Mutex<RecentSound>>, body: &BodySnapshot) -> Self {
        let ratios = match (&body.ratios, body.kind) {
            (Some(ratios), _) => ratios.clone(),
            (None, BodyKind::Sine) => Arc::from([1.0]),
            (None, _) => (1..=DEFAULT_MODE_COUNT).map(|k| k as f32).collect(),
        };
        Self {
            sound: Arc::clone(sound),
            ratios,
        }
    }

    /// The pitch within the frequency ratio `reach` of `hz` where this Voice beats most slowly
    /// against the partials now sounding. `None` when none is near.
    pub(crate) fn tune(&self, hz: f32, reach: f32) -> Option<f32> {
        let mut sound = self.sound.lock().unwrap_or_else(PoisonError::into_inner);
        sound.partials().tune(hz, &self.ratios, reach)
    }
}

/// The most recent habitat sound, as radiated.
pub(crate) struct RecentSound {
    ring: Vec<f32>,
    at: usize,
    bin_hz: f32,
    fft: Arc<dyn RealToComplex<f32>>,
    /// Shared by all births within one hop.
    partials: Option<HeardPartials>,
}

/// Magnitude spectrum of the recent sound.
pub(crate) struct HeardPartials {
    magnitude: Vec<f32>,
    quietest: f32,
    bin_hz: f32,
}

impl RecentSound {
    pub(crate) fn new(fs: f32) -> Self {
        let len = ((fs * LISTEN_SEC) as usize).max(16);
        Self {
            ring: vec![0.0; len],
            at: 0,
            // Zero-padded to twice the length, which the peak interpolation needs.
            bin_hz: fs / (2 * len) as f32,
            fft: RealFftPlanner::new().plan_fft_forward(2 * len),
            partials: None,
        }
    }

    pub(crate) fn hear(&mut self, pcm: &[f32]) {
        for &x in pcm {
            self.ring[self.at] = if x.is_finite() { x } else { 0.0 };
            self.at = (self.at + 1) % self.ring.len();
        }
        self.partials = None;
    }

    pub(crate) fn partials(&mut self) -> &HeardPartials {
        if self.partials.is_none() {
            self.partials = Some(self.analyze());
        }
        self.partials.as_ref().expect("analyzed above")
    }

    fn analyze(&self) -> HeardPartials {
        let len = self.ring.len();
        let mut input = self.fft.make_input_vec();
        let (older, newer) = (&self.ring[self.at..], &self.ring[..self.at]);
        for (i, (x, y)) in input.iter_mut().zip(older.iter().chain(newer)).enumerate() {
            *x = y * (0.5 - 0.5 * (TAU * (i as f32 + 0.5) / len as f32).cos());
        }
        let mut spectrum = self.fft.make_output_vec();
        self.fft
            .process(&mut input, &mut spectrum)
            .expect("buffers come from the same plan");
        let magnitude: Vec<f32> = spectrum.iter().map(|z| z.norm()).collect();
        HeardPartials {
            quietest: QUIETEST * magnitude.iter().copied().fold(0.0, f32::max),
            magnitude,
            bin_hz: self.bin_hz,
        }
    }
}

impl HeardPartials {
    /// Strongest spectral peak within the frequency ratio `reach` of `hz`, with its magnitude.
    fn nearest(&self, hz: f32, reach: f32) -> Option<(f32, f32)> {
        let m = &self.magnitude;
        let lo = (hz / reach / self.bin_hz).floor().max(1.0) as usize;
        let hi = ((hz * reach / self.bin_hz).ceil() as usize).min(m.len().checked_sub(2)?);
        let peak = (lo..=hi)
            .filter(|&b| m[b] >= self.quietest && m[b] >= m[b - 1] && m[b] > m[b + 1])
            .max_by(|&a, &b| m[a].total_cmp(&m[b]))?;
        let ln = |b: usize| m[b].max(f32::MIN_POSITIVE).ln();
        let (l, c, r) = (ln(peak - 1), ln(peak), ln(peak + 1));
        let found = (peak as f32 + 0.5 * (l - r) / (l - 2.0 * c + r)) * self.bin_hz;
        (found <= hz * reach && found >= hz / reach).then_some((found, m[peak]))
    }

    /// The pitch near `center_hz` with the slowest beats: it minimizes the summed beat rate,
    /// weighted by heard magnitude, between the Voice's own partials (`ratios`) and the heard
    /// partial within the frequency ratio `reach` of each. `None` when there is none.
    pub(crate) fn tune(&self, center_hz: f32, ratios: &[f32], reach: f32) -> Option<f32> {
        // The beat rate |ratio * f - hz| is ratio * |f - hz / ratio|, so the sum is smallest
        // at the weighted median of hz / ratio.
        let mut votes: Vec<(f32, f32)> = ratios
            .iter()
            .filter_map(|&ratio| {
                let (hz, magnitude) = self.nearest(center_hz * ratio, reach)?;
                Some((hz / ratio, magnitude * ratio))
            })
            .collect();
        votes.sort_by(|a, b| a.0.total_cmp(&b.0));
        let half = 0.5 * votes.iter().map(|vote| vote.1).sum::<f32>();
        let mut below = 0.0;
        for &(hz, weight) in &votes {
            below += weight;
            if below >= half {
                return Some(hz);
            }
        }
        None
    }
}

#[cfg(test)]
impl Ear {
    /// An ear with a six-partial harmonic body that has just heard `partials` (Hz, amplitude).
    pub(crate) fn having_heard(partials: &[(f64, f64)]) -> Self {
        Self {
            sound: Arc::new(Mutex::new(tests::heard(partials))),
            ratios: Arc::from(tests::HARMONIC),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) const HARMONIC: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

    pub(super) fn heard(partials: &[(f64, f64)]) -> RecentSound {
        let mut sound = RecentSound::new(48_000.0);
        let pcm: Vec<f32> = (0..20_000)
            .map(|i| {
                let t = std::f64::consts::TAU * f64::from(i) / 48_000.0;
                partials
                    .iter()
                    .map(|&(hz, a)| a * (t * hz).sin())
                    .sum::<f64>() as f32
            })
            .collect();
        for hop in pcm.chunks(512) {
            sound.hear(hop);
        }
        sound
    }

    fn cents(a: f32, b: f32) -> f32 {
        1200.0 * (a / b).log2()
    }

    #[test]
    fn a_bin_centre_moves_to_the_simple_ratio_beside_it() {
        let voice: Vec<_> = (1..=6)
            .map(|k| (237.0 * f64::from(k), 0.03 / f64::from(k)))
            .collect();
        let reach = (1.0f32 / 96.0).exp2();
        // The bin centre nearest 5/2 is 2.7 cents flat: a 4.6 Hz beat at the first coincidence.
        let tuned = heard(&voice)
            .partials()
            .tune(591.586, &HARMONIC, reach)
            .unwrap();
        assert!(cents(tuned, 592.5).abs() < 0.1, "tuned {tuned}");
    }

    #[test]
    fn a_partial_in_the_same_auditory_band_does_not_pull_the_pitch() {
        let mut sound = heard(&[(375.45, 0.02), (355.4, 0.03), (750.9, 0.01), (710.8, 0.015)]);
        let tuned = sound
            .partials()
            .tune(374.2, &HARMONIC, (1.0f32 / 96.0).exp2())
            .unwrap();
        assert!(cents(tuned, 375.45).abs() < 0.2, "tuned {tuned}");
    }

    #[test]
    fn a_pitch_with_nothing_to_tune_to_is_kept() {
        let reach = (1.0f32 / 96.0).exp2();
        assert_eq!(heard(&[]).partials().tune(300.0, &HARMONIC, reach), None);
        // 30 cents away is another pitch, not a mistuned coincidence.
        let far = 300.0 * (30.0f64 / 1200.0).exp2();
        assert_eq!(
            heard(&[(far, 0.1)]).partials().tune(300.0, &[1.0], reach),
            None
        );
        // Neither is the leakage of partials far away.
        assert_eq!(
            heard(&[(237.0, 0.1), (474.0, 0.05)])
                .partials()
                .tune(354.3, &[1.0], reach),
            None
        );
    }
}
