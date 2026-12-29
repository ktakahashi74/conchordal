//! When an attack would fit what has been heard. Resonators graded in log rate
//! follow the confirmed attacks of the mix. No single beat or meter is chosen,
//! and several positions can be expected at once.
//!
//! Reading rhythm with a gradient of tuned resonators is the idea of Large,
//! Herrera and Velasco (2015), here without their nonlinear oscillators or
//! layers. Agreement over pairs is the statistic of Vinck et al. (2010). The
//! window, the summed landscape and its use are author rules.

use super::attack_listener::HZ;
use std::f64::consts::TAU as TURN;

/// Rates of whole cycles from 2 s down to 125 ms.
const LOW_HZ: f64 = 0.5;
const PER_OCTAVE: usize = 24;
const RATES: usize = 4 * PER_OCTAVE + 1;
/// Each resonator forgets over this many of its own cycles.
pub(super) const MEMORY_CYCLES: f64 = 8.0;
/// Four seconds on the scene clock, beyond half a cycle of a 0.125 Hz body.
const AHEAD: usize = 4 * HZ;

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Resonator {
    /// Decayed sum of unit phasors, with the latest attack at phase zero.
    pub(super) z: [f64; 2],
    mass: f64,
    square: f64,
}

impl Resonator {
    pub(super) fn observe(&mut self, hz: f64, gap: f64) {
        self.observe_weighted(hz, gap, 1.0);
    }

    /// An attack that counts `weight` times. A negative weight speaks against its place.
    pub(super) fn observe_weighted(&mut self, hz: f64, gap: f64, weight: f64) {
        let keep = (-gap * hz / MEMORY_CYCLES).exp();
        let (s, c) = (TURN * hz * gap).sin_cos();
        let [re, im] = self.z;
        self.z = [keep * (re * c + im * s) + weight, keep * (im * c - re * s)];
        self.mass = keep * self.mass + weight.abs();
        self.square = keep * keep * self.square + weight * weight;
    }

    /// Phase agreement over distinct pairs. Leaving out the self pairs keeps a
    /// few unrelated attacks from looking regular.
    pub(super) fn support(&self) -> f64 {
        let power = self.z[0].powi(2) + self.z[1].powi(2);
        if self.mass > 0.0 {
            ((power - self.square) / self.mass.powi(2)).max(0.0)
        } else {
            0.0
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct AttackRhythm {
    fs: f64,
    last: Option<u64>,
    resonators: [(f64, Resonator); RATES],
    /// Expected fit from the latest attack onward, read by every Voice.
    ahead: Vec<f32>,
    /// The latest attack whose size is known, and that size.
    sized: Option<(u64, f32)>,
    #[cfg(feature = "research")]
    pub(crate) recent: super::attack_listener::RecentAttacks,
}

impl AttackRhythm {
    pub(super) fn new(fs: usize) -> Self {
        Self {
            fs: fs as f64,
            last: None,
            resonators: std::array::from_fn(|i| {
                let hz = LOW_HZ * (i as f64 / PER_OCTAVE as f64).exp2();
                (hz, Resonator::default())
            }),
            ahead: vec![0.0; AHEAD],
            sized: None,
            #[cfg(feature = "research")]
            recent: Default::default(),
        }
    }

    #[cfg(feature = "research")]
    pub(super) fn with_recent(mut self, recent: super::attack_listener::RecentAttacks) -> Self {
        self.recent = recent;
        self
    }

    pub(super) fn clear(&mut self) {
        self.last = None;
        self.sized = None;
        for (_, r) in &mut self.resonators {
            *r = Resonator::default();
        }
        self.ahead.fill(0.0);
    }

    pub(crate) fn observe(&mut self, tick: u64) {
        let gap = self.last.map_or(0.0, |t| (tick - t) as f64 / self.fs);
        self.last = Some(tick);
        let (mut best, mut sum) = (0.0_f64, 0.0);
        for (hz, r) in &mut self.resonators {
            r.observe(*hz, gap);
            best = best.max(r.support());
            sum += r.support();
        }
        self.ahead.fill(0.0);
        if sum == 0.0 {
            return;
        }
        // A weighted mean of cosines, scaled by the best support.
        for (hz, r) in &self.resonators {
            let gain = best / sum * r.support() / r.z[0].hypot(r.z[1]);
            if gain == 0.0 {
                continue;
            }
            let [mut re, mut im] = r.z.map(|x| gain * x);
            let (s, c) = (TURN * hz / HZ as f64).sin_cos();
            let keep = (-hz / (MEMORY_CYCLES * HZ as f64)).exp();
            for out in &mut self.ahead {
                *out += re as f32;
                (re, im) = (keep * (re * c + im * s), keep * (im * c - re * s));
            }
        }
    }

    pub(crate) fn last(&self) -> Option<u64> {
        self.last
    }

    /// The attack at `tick` grew to `size`, a share of the heard loudness.
    pub(super) fn set_sized(&mut self, tick: u64, size: f32) {
        self.sized = Some((tick, size));
    }

    pub(crate) fn sized(&self) -> Option<(u64, f32)> {
        self.sized
    }

    /// Frames between neighboring points of the landscape.
    pub(crate) fn step(&self) -> f64 {
        self.fs / HZ as f64
    }

    /// Fit of an attack heard at `at`, from -1 to 1. Zero without evidence.
    pub(crate) fn value(&self, at: f64) -> f32 {
        let Some(last) = self.last else { return 0.0 };
        let x = (at - last as f64) / self.fs * HZ as f64;
        if !(0.0..(AHEAD - 1) as f64).contains(&x) {
            return 0.0;
        }
        let i = x as usize;
        let w = x.fract() as f32;
        (1.0 - w) * self.ahead[i] + w * self.ahead[i + 1]
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    const FS: usize = 48_000;
    /// Unrelated attacks stay below this and a regular pattern rises above it.
    const CLEAR: f32 = 0.25;

    pub(crate) fn heard(times: impl IntoIterator<Item = f64>) -> AttackRhythm {
        let mut p = AttackRhythm::new(FS);
        for t in times {
            p.observe((t * FS as f64).round() as u64);
        }
        p
    }

    fn at(p: &AttackRhythm, sec: f64) -> f32 {
        p.value(sec * FS as f64)
    }

    #[test]
    fn regular_attacks_make_the_next_one_expected_and_its_middle_unexpected() {
        let p = heard((0..16).map(|k| 0.4 * f64::from(k)));
        let next = at(&p, 6.4);
        assert!(next > 1.5 * CLEAR, "{next}");
        assert!(at(&p, 6.2) < 0.0);
        assert!(at(&p, 6.4 + 0.06) < 0.6 * next);
        assert!((-1.0..=1.0).contains(&next));
    }

    #[test]
    fn an_uneven_pattern_supports_several_positions() {
        // Long-short in units of 0.25 s: attacks at 0, 2 of every 3.
        let p = heard((0..12).flat_map(|k| [0.75 * f64::from(k), 0.75 * f64::from(k) + 0.5]));
        let [on, second, rest, off] = [9.0, 9.5, 9.25, 9.125].map(|t| at(&p, t));
        assert!(on > CLEAR && second > CLEAR, "{on} {second}");
        assert!(on > rest && second > rest && rest > off, "{rest} {off}");
    }

    #[test]
    fn unrelated_attacks_leave_the_landscape_low() {
        let mut seed = 7;
        let mut t = 0.0;
        let p = heard((0..60).map(|_| {
            let u = crate::core::float::splitmix64_next(&mut seed) as f64 / u64::MAX as f64;
            t += 0.08 - 0.4 * (1.0 - u).ln();
            t
        }));
        let peak = (1..400).map(|i| at(&p, t + f64::from(i) / 200.0).abs());
        let peak = peak.fold(0.0, f32::max);
        assert!(peak < CLEAR, "{peak}");
    }

    #[test]
    fn it_is_neutral_before_evidence_after_clearing_and_long_after_sound() {
        let mut p = heard([0.0]);
        assert_eq!(at(&p, 0.4), 0.0);
        p = heard((0..16).map(|k| 0.4 * f64::from(k)));
        assert_eq!(at(&p, 6.0 + 4.0), 0.0);
        assert_eq!(at(&p, 5.9), 0.0);
        p.clear();
        assert_eq!(at(&p, 6.4), 0.0);
    }
}
