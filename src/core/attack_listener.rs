//! Attacks heard in the habitat mix, without a source label. A change in the
//! auditory power spectrum is confirmed only while a component is still growing.

use super::attack_rhythm::AttackRhythm;
use super::auditory_frontend::{AuditoryFrontEnd, PowerObserver};
use super::log2space::Log2Space;
use super::onset::{OnsetDetector, REFRACTORY_SEC};
use super::onset_habituation::POWER_FLOOR;
use std::sync::Arc;

/// Updates per second of the listener and of the rhythm it feeds.
pub(super) const HZ: usize = 200;
const STEP: f32 = 1.0 / HZ as f32;
const CONFIRM: usize = (0.5 * REFRACTORY_SEC * HZ as f32) as usize;
const LAG: usize = CONFIRM / 2;

pub(crate) struct AttackListener {
    space: Log2Space,
    fs: usize,
    observer: PowerObserver,
    rhythm: Arc<AttackRhythm>,
    block: Vec<f32>,
    filled: usize,
    phase: usize,
    end: u64,
    detector: OnsetDetector,
    confirming: usize,
    previous: [Vec<f32>; LAG],
    cursor: usize,
    before: Vec<f32>,
}

impl AttackListener {
    pub(crate) fn new(space: &Log2Space, fs: usize) -> Self {
        let size = fs / HZ;
        let block = vec![0.0; size];
        let mut observer =
            AuditoryFrontEnd::selected(space.clone(), fs as f32, size, size).power_observer();
        // Reserve the bank's complex input before the first audio arrives.
        observer.process(&block);
        observer.reset();
        let n = space.n_bins();
        Self {
            space: space.clone(),
            fs,
            observer,
            rhythm: Arc::new(AttackRhythm::new(fs)),
            block,
            filled: 0,
            phase: 0,
            end: 0,
            detector: OnsetDetector::default(),
            confirming: 0,
            previous: std::array::from_fn(|_| vec![0.0; n]),
            cursor: 0,
            before: vec![0.0; n],
        }
    }

    /// Voices may hold this while they decide. They must let go before the next `process`.
    pub(crate) fn rhythm(&self) -> &Arc<AttackRhythm> {
        &self.rhythm
    }

    fn rhythm_mut(&mut self) -> &mut AttackRhythm {
        Arc::get_mut(&mut self.rhythm).expect("Voices let go of the rhythm before listening")
    }

    fn clear(&mut self, at: u64) {
        self.rhythm_mut().clear();
        self.observer.reset();
        self.filled = 0;
        self.phase = 0;
        self.end = at;
        self.detector = OnsetDetector::default();
        self.confirming = 0;
        for row in &mut self.previous {
            row.fill(0.0);
        }
        self.cursor = 0;
    }

    pub(crate) fn process(&mut self, start: u64, mut samples: &[f32]) {
        if self.end != start {
            self.clear(start);
        }
        while !samples.is_empty() {
            let take = (self.block.len() - self.filled).min(samples.len());
            if let Some(i) = samples[..take].iter().rposition(|x| !x.is_finite()) {
                self.clear(self.end + i as u64 + 1);
                samples = &samples[i + 1..];
                continue;
            }
            self.block[self.filled..self.filled + take].copy_from_slice(&samples[..take]);
            self.filled += take;
            self.end += take as u64;
            samples = &samples[take..];
            if self.filled == self.block.len() {
                self.filled = 0;
                self.observer.process(&self.block);
                // At 44.1 kHz the bank needs a whole number of samples per block,
                // while the listener's clock needs exactly 200 updates per second.
                self.phase += self.block.len() * HZ;
                if self.phase >= self.fs {
                    self.phase -= self.fs;
                    self.update();
                }
            }
        }
    }

    fn update(&mut self) {
        let Some(power) = self.observer.power() else {
            return;
        };
        self.space
            .assert_scan_len_named(power, "attack_listener_power_scan");
        let past = &mut self.previous[self.cursor];
        let (mut mass, mut rise, mut prior) = (0.0, 0.0, 0.0);
        for (&x, &old) in power.iter().zip(past.iter()) {
            mass += x;
            prior += old;
            rise += (x - old).max(0.0);
        }
        if !mass.is_finite() {
            self.clear(self.end);
            return;
        }
        // The end of a sound belongs to the signal. The bank keeps ringing after it.
        let energy: f64 = self.block.iter().map(|&s| f64::from(s).powi(2)).sum();
        let audible = energy > f64::from(POWER_FLOOR) * self.block.len() as f64;
        let flux = if audible && mass > POWER_FLOOR {
            rise / mass.max(prior)
        } else {
            0.0
        };
        // Log loss of spectral overlap, saturated at one nat. A new component within
        // a continuing sound can be as salient as a start from silence.
        let change = -(1.0 - flux).max((-1.0_f32).exp()).ln();
        let mut attack = false;
        if self.detector.process(STEP, change).fired {
            self.before.copy_from_slice(past);
            self.confirming = CONFIRM;
        } else if self.confirming > 0 {
            self.confirming -= 1;
            attack = self.confirming == 0 && audible && has_grown(power, &self.before);
        }
        past.copy_from_slice(power);
        self.cursor = (self.cursor + 1) % LAG;
        if attack {
            // The attack began when the change was first detected.
            let at = self.end - (CONFIRM * self.fs / HZ) as u64;
            self.rhythm_mut().observe(at);
        }
    }
}

/// Whether a spectral peak gained power. A disappearing peak causes no attack.
fn has_grown(power: &[f32], before: &[f32]) -> bool {
    (1..power.len() - 1).any(|i| {
        power[i] >= power[i - 1]
            && power[i] > power[i + 1]
            && (i - 1..=i + 1)
                .map(|j| (power[j] - before[j]).max(0.0))
                .sum::<f32>()
                > POWER_FLOOR
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn space() -> Log2Space {
        Log2Space::new(55.0, 8000.0, 48)
    }

    /// Ringing tones struck at `times`, alternating between two pitches.
    fn strikes(fs: usize, times: &[f64], sec: f64) -> Vec<f32> {
        let mut pcm = vec![0.0; (sec * fs as f64) as usize];
        for (k, &t) in times.iter().enumerate() {
            let hz = [220.0, 330.0][k % 2];
            let from = (t * fs as f64).round() as usize;
            for (i, x) in pcm[from..].iter_mut().enumerate() {
                let t = i as f32 / fs as f32;
                *x += 0.1 * (t / 0.005).min(1.0) * (-t / 0.25).exp() * (TAU * hz * t).sin();
            }
        }
        pcm
    }

    #[test]
    fn it_hears_each_strike_once_and_near_its_start_at_both_rates_and_any_hop() {
        let times: Vec<f64> = (0..8).map(|k| 0.5 + 0.4 * f64::from(k)).collect();
        for fs in [44_100, 48_000] {
            for hop in [512, 777] {
                let mut ear = AttackListener::new(&space(), fs);
                let mut heard = Vec::new();
                let mut now = 0;
                for part in strikes(fs, &times, 4.0).chunks(hop) {
                    ear.process(now, part);
                    now += part.len() as u64;
                    let last = ear.rhythm().last();
                    if last != heard.last().copied() {
                        heard.extend(last);
                    }
                }
                let heard: Vec<f64> = heard.iter().map(|&t| t as f64 / fs as f64).collect();
                assert_eq!(heard.len(), times.len(), "{fs} {hop}: {heard:?}");
                for (h, t) in heard.iter().zip(&times) {
                    assert!((0.0..0.04).contains(&(h - t)), "{fs} {hop}: {heard:?}");
                }
            }
        }
    }

    #[test]
    fn silence_a_steady_tone_and_an_ending_are_no_attacks() {
        let fs = 48_000;
        let tone: Vec<f32> = (0..2 * fs)
            .map(|i| 0.1 * (TAU * 220.0 * i as f32 / fs as f32).sin())
            .collect();
        let mut ear = AttackListener::new(&space(), fs);
        ear.process(0, &vec![0.0; fs]);
        assert_eq!(ear.rhythm().last(), None);
        ear.process(fs as u64, &tone);
        let start = ear.rhythm().last().expect("the start of the tone");
        ear.process(3 * fs as u64, &vec![0.0; fs]);
        assert_eq!(ear.rhythm().last(), Some(start));
    }

    #[test]
    fn a_gap_or_an_unknown_sample_forgets_what_was_heard() {
        let fs = 48_000;
        let pcm = strikes(fs, &[0.2, 0.6, 1.0], 1.5);
        let heard = || {
            let mut ear = AttackListener::new(&space(), fs);
            ear.process(0, &pcm);
            assert!(ear.rhythm().last().is_some());
            ear
        };
        let mut ear = heard();
        ear.process(pcm.len() as u64 + 1, &[0.0; 512]);
        assert_eq!(ear.rhythm().last(), None);
        let mut ear = heard();
        ear.process(pcm.len() as u64, &[f32::NAN; 512]);
        assert_eq!(ear.rhythm().last(), None);
    }

    #[cfg(feature = "profile-alloc")]
    #[test]
    fn listening_allocates_nothing() {
        let fs = 48_000;
        let pcm = strikes(fs, &[0.2, 0.6, 1.0, 1.4], 2.0);
        let mut ear = AttackListener::new(&space(), fs);
        crate::runtime_profile::begin_allocations();
        for (i, part) in pcm.chunks_exact(512).enumerate() {
            ear.process(512 * i as u64, part);
        }
        let a = crate::runtime_profile::finish_allocations().unwrap();
        assert!(ear.rhythm().last().is_some());
        assert_eq!((a.count, a.bytes), (0, 0));
    }
}
