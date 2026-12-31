//! Attacks heard in a mix, without a source label. An attack is loudness gained
//! beyond what was just audible, as a share of all the loudness heard.
//!
//! Loudness follows the power law of Stevens in each critical band, and what was
//! heard fades like forward masking. A held sound, its ripple and its ending gain
//! nothing. Slow, deep beating between partials does, and is heard as a pulse.
//! The three constants below are engineering values, checked against the struck
//! notes, drops and strands of the samples (technote ledger, section 9.3.159).

use super::attack_rhythm::AttackRhythm;
use super::auditory_frontend::CriticalBands;
use super::onset::{Heard, Onset, REFRACTORY_SEC};
use super::onset_habituation::POWER_FLOOR;
use std::sync::Arc;

/// Updates per second of the listener and of the rhythm it feeds.
pub(super) const HZ: usize = 200;
/// How long a heard level keeps masking a new one.
const FADE_SEC: f32 = 0.4;
/// The gains of this many updates belong to one attack: 40 ms.
const GATHER: usize = HZ / 25;
/// Share of the heard loudness that an attack must add.
const SHARE: f32 = 0.15;
/// Share of the largest gain from which an attack has begun.
const BEGIN: f32 = 0.3;
const REFRACTORY: usize = (REFRACTORY_SEC * HZ as f32) as usize;

/// A habitat attack may still be growing when a Voice arrives.
pub(crate) type RecentAttacks = std::collections::VecDeque<(u64, Option<f32>)>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Attack {
    pub(crate) tick: u64,
    /// End of the audio that revealed it.
    pub(crate) known: u64,
}

#[derive(Clone)]
pub(crate) struct AttackListener {
    fs: usize,
    bands: CriticalBands,
    block: Vec<f32>,
    filled: usize,
    phase: usize,
    end: u64,
    /// Fading loudness of each band.
    audible: Vec<f32>,
    gains: [f32; GATHER],
    cursor: usize,
    share: f32,
    armed: bool,
    wait: usize,
    salience: f32,
    /// Attacks found by the latest `process`.
    attacks: Vec<Attack>,
    rhythm: Option<Arc<AttackRhythm>>,
    /// Before the first follower, only the habitat ear keeps the attack history.
    recent: RecentAttacks,
    /// The attack that is still growing, with the most new loudness gathered so far.
    growing: Option<(u64, f32)>,
    /// The latest attack whose size is known.
    #[cfg(feature = "research")]
    sized: Option<(u64, f32)>,
}

impl AttackListener {
    pub(crate) fn new(fs: usize) -> Self {
        let block = vec![0.0; fs / HZ];
        let mut bands = CriticalBands::new(fs as f32);
        // Reserve the bank's complex input before the first audio arrives.
        bands.process(&block);
        bands.reset();
        Self {
            fs,
            audible: vec![0.0; bands.len()],
            bands,
            block,
            filled: 0,
            phase: 0,
            end: 0,
            gains: [0.0; GATHER],
            cursor: 0,
            share: 0.0,
            armed: true,
            wait: 0,
            salience: 0.0,
            attacks: Vec::with_capacity(16),
            rhythm: None,
            recent: Default::default(),
            growing: None,
            #[cfg(feature = "research")]
            sized: None,
        }
    }

    pub(crate) fn for_habitat(fs: usize) -> Self {
        let mut ear = Self::new(fs);
        // The refractory period bounds detections. Allow for backdating the onset.
        let updates = (super::body_meter::MEMORY_SEC * HZ as f64).ceil() as usize;
        ear.recent = RecentAttacks::with_capacity((updates + GATHER).div_ceil(REFRACTORY) + 1);
        ear
    }

    fn recent_mut(&mut self) -> &mut RecentAttacks {
        if let Some(rhythm) = &mut self.rhythm {
            &mut Arc::get_mut(rhythm)
                .expect("rhythm returned before listening")
                .recent
        } else {
            &mut self.recent
        }
    }

    /// The rhythm of the attacks from the first call on. Voices may hold it while they
    /// decide. They must let go before the next `process`.
    pub(crate) fn rhythm(&mut self) -> &Arc<AttackRhythm> {
        self.rhythm.get_or_insert_with(|| {
            let rhythm = AttackRhythm::new(self.fs);
            let rhythm = rhythm.with_recent(std::mem::take(&mut self.recent));
            Arc::new(rhythm)
        })
    }

    #[cfg(feature = "research")]
    pub(crate) fn known_rhythm(&self) -> Option<&AttackRhythm> {
        self.rhythm.as_deref()
    }

    /// The rhythm, with a listening body for each stance in `sways` moved on to `now`.
    pub(crate) fn rhythm_with_bodies(
        &mut self,
        sways: impl Iterator<Item = f32>,
        now: u64,
        hop: u64,
    ) -> &Arc<AttackRhythm> {
        self.rhythm();
        self.with_rhythm(|rhythm| rhythm.move_bodies(sways, now, hop));
        self.rhythm()
    }

    fn with_rhythm(&mut self, change: impl FnOnce(&mut AttackRhythm)) {
        if let Some(rhythm) = &mut self.rhythm {
            change(Arc::get_mut(rhythm).expect("Voices let go of the rhythm before listening"));
        }
    }

    fn clear(&mut self, at: u64) {
        self.with_rhythm(AttackRhythm::clear);
        self.bands.reset();
        self.filled = 0;
        self.phase = 0;
        self.end = at;
        self.audible.fill(0.0);
        self.gains = [0.0; GATHER];
        self.share = 0.0;
        self.armed = true;
        self.wait = 0;
        self.growing = None;
        #[cfg(feature = "research")]
        {
            self.sized = None;
        }
        self.recent_mut().clear();
    }

    pub(crate) fn process(&mut self, start: u64, mut samples: &[f32]) {
        self.attacks.clear();
        self.salience = 0.0;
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
                // At 44.1 kHz a block needs a whole number of samples, while the
                // listener's clock needs exactly 200 updates per second.
                self.phase += self.block.len() * HZ;
                let update = self.phase >= self.fs;
                if update {
                    self.phase -= self.fs;
                }
                self.hear(update);
            }
        }
    }

    fn hear(&mut self, update: bool) {
        let power = self.bands.process(&self.block);
        if !update {
            return;
        }
        let keep = (-1.0 / (FADE_SEC * HZ as f32)).exp();
        let (mut gain, mut total) = (0.0, 0.0);
        for (&power, audible) in power.iter().zip(&mut self.audible) {
            let loudness = (power / POWER_FLOOR + 1.0).powf(0.3) - 1.0;
            gain += (loudness - *audible).max(0.0);
            // Far below the floor, the fading level ends before it turns subnormal.
            let fading = if *audible > 1e-6 {
                keep * *audible
            } else {
                0.0
            };
            *audible = loudness.max(fading);
            total += *audible;
        }
        if !total.is_finite() {
            self.clear(self.end);
            return;
        }
        self.gains[self.cursor] = gain;
        self.cursor = (self.cursor + 1) % GATHER;
        // Below a unit of loudness near the floor, a share would mean nothing.
        let gathered = self.gains.iter().sum::<f32>();
        self.share = gathered / total.max(1.0);
        self.salience = self.salience.max(self.share.min(1.0));
        self.wait = self.wait.saturating_sub(1);
        // An attack has its size once no new one could begin: the most new loudness that it
        // gathered. After a silence every attack is nearly all that is heard, so its share
        // would not tell a strong one from a weak one.
        if let Some((tick, size)) = self.growing {
            let size = size.max(gathered);
            self.growing = Some((tick, size));
            if self.wait == 0 {
                self.growing = None;
                #[cfg(feature = "research")]
                {
                    self.sized = Some((tick, size));
                }
                if let Some((_, value)) = self.recent_mut().back_mut() {
                    *value = Some(size);
                }
                self.with_rhythm(|rhythm| rhythm.set_sized(tick, size));
            }
        }
        self.armed |= self.share < 0.5 * SHARE;
        if self.armed && self.wait == 0 && self.share >= SHARE {
            self.armed = false;
            self.wait = REFRACTORY;
            // Among the gathered gains, the attack began at the first that counts. A Voice
            // that plays with a beat it hears late would slow that beat down.
            let largest = self.gains.iter().fold(0.0, |a: f32, &b| a.max(b));
            let since = (1..=GATHER)
                .rev()
                .find(|k| self.gains[(self.cursor + GATHER - k) % GATHER] >= BEGIN * largest)
                .unwrap_or(1);
            let back = (since as f64 - 0.5) * self.block.len() as f64;
            let tick = self.end.saturating_sub(back as u64);
            let known = self.end;
            self.attacks.push(Attack { tick, known });
            {
                let recent = self.recent_mut();
                if recent.capacity() > 0 {
                    if recent.len() == recent.capacity() {
                        recent.pop_front();
                    }
                    recent.push_back((tick, None));
                }
            }
            self.with_rhythm(|rhythm| rhythm.observe(tick));
            self.growing = Some((tick, gathered));
        }
    }

    pub(crate) fn attacks(&self) -> &[Attack] {
        &self.attacks
    }

    /// The latest attack whose size is known, and that size: the loudness that it added.
    #[cfg(feature = "research")]
    pub(crate) fn sized(&self) -> Option<(u64, f32)> {
        self.sized
    }

    /// The latest `process` as evidence for a meter that advances by the same hop.
    pub(crate) fn heard(&self, hop: usize) -> Heard {
        let start = self.end - hop as u64;
        Heard {
            salience: self.salience,
            onset: self
                .attacks
                .last()
                .map_or(Onset::default(), |attack| Onset {
                    fired: true,
                    frac: ((attack.tick as f64 - start as f64) / hop as f64) as f32,
                }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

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

    /// Held sines of (frequency, amplitude), with phases spread by their order.
    fn held(fs: usize, tones: &[(f32, f32)], sec: f64) -> Vec<f32> {
        (0..(sec * fs as f64) as usize)
            .map(|i| {
                let t = i as f64 / fs as f64;
                (tones.iter().enumerate())
                    .map(|(k, &(hz, amp))| {
                        let turn = f64::from(hz) * t + 0.37 * k as f64;
                        amp * (TAU * turn.fract() as f32).sin()
                    })
                    .sum()
            })
            .collect()
    }

    /// Attack times in seconds, heard hop by hop.
    fn heard(fs: usize, hop: usize, pcm: &[f32]) -> Vec<f64> {
        let mut ear = AttackListener::new(fs);
        let mut times = Vec::new();
        for (i, part) in pcm.chunks(hop).enumerate() {
            ear.process((i * hop) as u64, part);
            times.extend(ear.attacks().iter().map(|a| a.tick as f64 / fs as f64));
            assert_eq!(ear.heard(part.len()).onset.fired, !ear.attacks().is_empty());
        }
        times
    }

    #[test]
    fn it_hears_each_strike_once_and_near_its_start_at_both_rates_and_any_hop() {
        let times: Vec<f64> = (0..8).map(|k| 0.5 + 0.4 * f64::from(k)).collect();
        for fs in [44_100, 48_000] {
            for hop in [512, 777] {
                let heard = heard(fs, hop, &strikes(fs, &times, 4.0));
                assert_eq!(heard.len(), times.len(), "{fs} {hop}: {heard:?}");
                for (h, t) in heard.iter().zip(&times) {
                    assert!((0.0..0.04).contains(&(h - t)), "{fs} {hop}: {heard:?}");
                }
            }
        }
    }

    #[test]
    fn held_sound_is_one_attack_whatever_its_level_and_its_partials_do() {
        let fs = 48_000;
        let harmonics = |f0: f32| (1..=6).map(move |k| (k as f32 * f0, 0.05 / k as f32));
        let chord: Vec<_> = [110.0, 165.0, 220.0, 277.2]
            .into_iter()
            .flat_map(harmonics)
            .collect();
        for tones in [
            vec![(220.0, 0.1)],
            vec![(1000.0, 0.02)],
            harmonics(220.0).collect(),
            chord,
        ] {
            for gain in [0.1, 1.0] {
                let tones: Vec<_> = tones.iter().map(|&(hz, a)| (hz, gain * a)).collect();
                let mut pcm = vec![0.0; fs / 2];
                pcm.extend(held(fs, &tones, 5.0));
                for (i, x) in pcm.iter_mut().rev().take(960).enumerate() {
                    *x *= i as f32 / 960.0;
                }
                pcm.extend(vec![0.0; fs]);
                let heard = heard(fs, 512, &pcm);
                assert!(heard.len() == 1 && heard[0] < 0.55, "{tones:?}: {heard:?}");
            }
        }
    }

    #[test]
    fn steady_flora_partials_are_no_attacks() {
        // Recorded partials whose ripple the former energy difference counted as onsets.
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/research/felt_input_steady.json"))
                .unwrap();
        for case in fixtures["cases"].as_array().unwrap() {
            let tones: Vec<(f32, f32)> = (case["tones"].as_array().unwrap().iter())
                .map(|t| [0, 1].map(|k| t[k].as_f64().unwrap()))
                .map(|[hz, power]| (hz as f32, (2.0 * power).sqrt() as f32))
                .collect();
            let heard = heard(48_000, 512, &held(48_000, &tones, 10.0));
            assert!(
                heard.iter().all(|&t| t < 0.1),
                "{}: {heard:?}",
                case["name"]
            );
        }
    }

    #[test]
    fn a_new_voice_in_a_chord_is_an_attack() {
        let fs = 48_000;
        let chord = held(fs, &[(220.0, 0.05), (330.0, 0.05), (440.0, 0.05)], 4.0);
        for hz in [98.0, 660.0, 5000.0] {
            let mut pcm = chord.clone();
            for (x, new) in pcm[2 * fs..].iter_mut().zip(held(fs, &[(hz, 0.05)], 2.0)) {
                *x += new;
            }
            let mut ear = AttackListener::new(fs);
            ear.process(0, &pcm);
            let [first, second] = ear.attacks() else {
                panic!("{hz}: {:?}", ear.attacks())
            };
            assert!(first.tick < fs as u64 / 20);
            assert!((2 * fs as u64..2 * fs as u64 + 2400).contains(&second.tick));
        }
    }

    #[test]
    fn a_strike_is_as_salient_at_any_level_and_a_louder_one_is_more_salient() {
        let fs = 48_000;
        let salience = |gains: [f32; 2]| {
            let mut pcm = strikes(fs, &[0.5], 2.0);
            pcm.iter_mut().for_each(|x| *x *= gains[0]);
            for (x, y) in pcm[fs / 2..].iter_mut().zip(strikes(fs, &[0.5], 1.5)) {
                *x += gains[1] * y;
            }
            let mut ear = AttackListener::new(fs);
            let mut second = 0.0_f32;
            for (i, part) in pcm.as_chunks::<512>().0.iter().enumerate() {
                ear.process(512 * i as u64, part);
                if i > 48_000 * 9 / 10 / 512 {
                    second = second.max(ear.heard(512).salience);
                }
            }
            second
        };
        let [equal, scaled, louder] = [[1.0, 1.0], [0.25, 0.25], [1.0, 2.0]].map(salience);
        assert!((equal - scaled).abs() < 0.05, "{equal} {scaled}");
        assert!(louder > equal + 0.05, "{louder} {equal}");
    }

    #[test]
    fn a_late_follower_can_rehear_attacks_without_changing_the_shared_rhythm() {
        let fs = 48_000;
        let mut ear = AttackListener::for_habitat(fs);
        let pcm = strikes(fs, &[0.2, 0.6, 1.0], 1.5);
        ear.process(0, &pcm);
        let shared = ear.rhythm();
        assert_eq!(shared.last(), None);
        assert_eq!(shared.recent.len(), 3);
        assert!(
            shared
                .recent
                .iter()
                .all(|(_, size)| size.is_some_and(|s| s > 0.0))
        );
        let cap = shared.recent.capacity();
        for i in 1..=cap / 3 {
            ear.process((i * pcm.len()) as u64, &pcm);
        }
        assert_eq!(ear.rhythm().recent.len(), cap);
        assert!(ear.rhythm().recent.front().unwrap().0 > 0);
        ear.process(0, &[0.0; 512]);
        assert!(ear.rhythm().recent.is_empty());
    }

    #[test]
    fn a_body_groups_a_struck_pulse_from_its_louder_strikes() {
        use crate::core::body_meter::{Body, BodyMeter};
        let fs = 48_000;
        let times: Vec<f64> = (0..48).map(|k| 0.5 * f64::from(k) + 0.2).collect();
        let place = |loud: usize| {
            // Every fourth strike is 12 dB louder. The strikes ring for about 0.25 s.
            let mut pcm = strikes(fs, &times, 24.0);
            let ring = strikes(fs, &[0.0], 0.5);
            for t in times.iter().skip(loud).step_by(4) {
                let from = (t * fs as f64).round() as usize;
                for (x, y) in pcm[from..].iter_mut().zip(&ring) {
                    *x += 3.0 * y;
                }
            }
            let mut ear = AttackListener::for_habitat(fs);
            ear.process(0, &pcm);
            let attacks: Vec<_> = ear.rhythm().recent.iter().copied().collect();
            let mut body = BodyMeter::new(fs, Body::human());
            let (mut strong, mut weak) = (Vec::new(), Vec::new());
            for (tick, size) in attacks {
                let k = ((tick as f64 / fs as f64 - 0.2) / 0.5).round() as usize;
                let size = f64::from(size.unwrap());
                if k % 4 == loud {
                    &mut strong
                } else {
                    &mut weak
                }
                .push(size);
                body.observe(tick);
                body.weigh_attack(tick, size);
            }
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
            assert!(
                mean(&strong) > 1.8 * mean(&weak),
                "{loud}: {strong:?} {weak:?}"
            );
            // The last strike has place 3. How many strikes ago did the whole body arrive?
            let whole = body.parts()[0];
            assert!((whole.hz - 0.5).abs() < 0.03, "{whole:?}");
            (3 + 4 - (4.0 * whole.phase).round() as usize % 4) % 4
        };
        for loud in 0..4 {
            assert_eq!(place(loud), loud);
        }
    }

    #[test]
    fn a_gap_or_an_unknown_sample_forgets_what_was_heard() {
        let fs = 48_000;
        let pcm = strikes(fs, &[0.2, 0.6, 1.0], 1.5);
        let heard = || {
            let mut ear = AttackListener::new(fs);
            ear.rhythm();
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
        let mut ear = AttackListener::for_habitat(fs);
        let cap = ear.rhythm().recent.capacity();
        assert_eq!(cap, 335);
        ear.recent_mut().resize(cap, (0, None));
        crate::runtime_profile::begin_allocations();
        for (i, part) in pcm.as_chunks::<512>().0.iter().enumerate() {
            ear.process(512 * i as u64, part);
        }
        let a = crate::runtime_profile::finish_allocations().unwrap();
        assert!(ear.rhythm().last().is_some());
        assert_eq!(ear.rhythm().recent.len(), cap);
        assert_eq!((a.count, a.bytes), (0, 0));
    }
}
