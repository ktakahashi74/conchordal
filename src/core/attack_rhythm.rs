//! When an attack would fit what has been heard. Resonators graded in log rate
//! follow the confirmed attacks of the mix. No single beat or meter is chosen,
//! and several positions can be expected at once.
//!
//! Reading rhythm with a gradient of tuned resonators is the idea of Large,
//! Herrera and Velasco (2015), here without their nonlinear oscillators or
//! layers. Agreement over pairs is the statistic of Vinck et al. (2010). The
//! window, the summed landscape and its use are author rules.

use super::attack_listener::HZ;
use super::body_meter::{Body, BodyMeter, MEMORY_SEC};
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
    pub(crate) recent: super::attack_listener::RecentAttacks,
    bodies: Vec<ListeningBody>,
}

/// A body that has followed the attacks since a Voice first moved with its stance.
/// Bodies that hear the same sound with the same stance move alike, whenever their
/// Voices came in, so one stands for all of them.
#[derive(Debug, Clone)]
struct ListeningBody {
    sway: f32,
    meter: BodyMeter,
    /// When a Voice last moved with it.
    used: u64,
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
            recent: Default::default(),
            bodies: Vec::new(),
        }
    }

    pub(super) fn with_recent(mut self, recent: super::attack_listener::RecentAttacks) -> Self {
        self.recent = recent;
        self
    }

    pub(super) fn clear(&mut self) {
        self.last = None;
        for (_, r) in &mut self.resonators {
            *r = Resonator::default();
        }
        self.ahead.fill(0.0);
        self.bodies.clear();
    }

    /// Move the listening bodies on to `now`, one for each stance in `sways`.
    ///
    /// A new stance takes over from the body that has listened longest, and the first
    /// body hears the recent attacks again. A stance that no Voice has kept for as long
    /// as attacks are remembered is forgotten.
    pub(crate) fn move_bodies(&mut self, sways: impl Iterator<Item = f32>, now: u64, hop: u64) {
        for body in &mut self.bodies {
            body.meter.advance(now);
        }
        for sway in sways {
            if let Some(body) = self.bodies.iter_mut().find(|b| b.sway == sway) {
                body.used = now;
                continue;
            }
            let meter = match self.bodies.first() {
                Some(longest) => longest.meter.clone().swaying(f64::from(sway)),
                None => self.rehear(sway, now, hop),
            };
            self.bodies.push(ListeningBody {
                sway,
                meter,
                used: now,
            });
        }
        let kept = (MEMORY_SEC * self.fs) as u64;
        self.bodies.retain(|b| now.saturating_sub(b.used) <= kept);
    }

    /// A body with the stance `sway` that has just heard the recent attacks.
    fn rehear(&self, sway: f32, now: u64, hop: u64) -> BodyMeter {
        let mut meter = BodyMeter::new(self.fs as usize, Body::human()).swaying(f64::from(sway));
        let from = now.saturating_sub((MEMORY_SEC * self.fs).round() as u64);
        let mut attacks = (self.recent.iter().copied())
            .skip_while(|(tick, _)| *tick < from)
            .peekable();
        if let Some(&(first, _)) = attacks.peek().filter(|(tick, _)| *tick < now) {
            // Between attacks the parts carry one another at the ordinary hop rate.
            for remaining in (0..=(now - first) / hop).rev() {
                let at = now - remaining * hop;
                while let Some((tick, size)) = attacks.next_if(|(tick, _)| *tick < at) {
                    meter.observe(tick);
                    if let Some(size) = size {
                        meter.weigh_attack(tick, f64::from(size));
                    }
                }
                meter.advance(at);
            }
        }
        meter
    }

    /// The listening body with the stance `sway`.
    pub(crate) fn body(&self, sway: f32) -> Option<&BodyMeter> {
        (self.bodies.iter())
            .find(|b| b.sway == sway)
            .map(|b| &b.meter)
    }

    pub(crate) fn observe(&mut self, tick: u64) {
        for body in &mut self.bodies {
            body.meter.observe(tick);
        }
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
        for body in &mut self.bodies {
            body.meter.weigh_attack(tick, f64::from(size));
        }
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

    /// The rhythm after a pulse of 0.5 s from 0 up to `until`, with a listening body for
    /// each `(sway, from)` that Voices move with from `from` on.
    fn moved(stances: &[(f32, f64)], until: f64) -> AttackRhythm {
        let tick = |sec: f64| (sec * FS as f64) as u64;
        let mut p = AttackRhythm::new(FS);
        for now in (0..tick(until)).step_by(512) {
            if now % 24_000 < 512 {
                p.observe(now - now % 24_000);
            }
            let sways = stances.iter().filter(|(_, from)| now >= tick(*from));
            p.move_bodies(sways.map(|(sway, _)| *sway), now, 512);
        }
        p
    }

    /// Where the whole body arrives, as a fraction of its cycle of four pulses.
    fn head(p: &AttackRhythm, sway: f32) -> f64 {
        let (at, period) = p.body(sway).unwrap().next_arrival(0, 0.0).unwrap();
        assert!((period / FS as f64 - 2.0).abs() < 0.05, "{period}");
        (at / FS as f64 / 2.0).rem_euclid(1.0)
    }

    #[test]
    fn a_stance_that_comes_in_late_moves_to_the_head_that_the_others_have() {
        let apart = |a: f64, b: f64| (a - b - (a - b).round()).abs();
        // An even pulse does not say where a group of four begins. A body that starts to
        // listen at another pulse therefore puts its head elsewhere.
        let alone = |from: f64| {
            let mut late = moved(&[], from);
            for now in ((from * FS as f64) as u64..40 * FS as u64).step_by(512) {
                if now % 24_000 < 512 {
                    late.observe(now - now % 24_000);
                }
                late.move_bodies([0.5].into_iter(), now, 512);
            }
            head(&late, 0.5)
        };
        let first = head(&moved(&[(1.0, 0.0)], 40.0), 1.0);
        let elsewhere = [30.25, 30.75, 31.25, 31.75].map(|from| apart(alone(from), first));
        assert!(elsewhere.iter().any(|d| *d > 0.2), "{elsewhere:?}");
        // With the others already moving, it takes theirs, whenever it comes in.
        for from in [30.25, 30.75, 31.25, 31.75] {
            let p = moved(&[(1.0, 0.0), (0.5, from)], 40.0);
            assert!(apart(head(&p, 0.5), head(&p, 1.0)) < 0.05, "{from}");
        }
    }

    #[test]
    fn a_stance_is_kept_for_as_long_as_attacks_are_remembered() {
        let mut p = moved(&[(1.0, 0.0)], 10.0);
        let at = |sec: u64| sec * FS as u64;
        p.move_bodies(std::iter::empty(), at(29), 512);
        assert!(p.body(1.0).is_some());
        p.move_bodies(std::iter::empty(), at(31), 512);
        assert!(p.body(1.0).is_none());
    }

    #[test]
    fn only_recent_attacks_can_start_a_body() {
        let moving = |sec: u64| {
            let mut p = heard([]);
            p.recent.extend((0..16).map(|i| (i * 24_000, Some(0.5))));
            p.move_bodies([1.0].into_iter(), sec * FS as u64, 512);
            p.body(1.0).unwrap().next_arrival(1, 0.0).is_some()
        };
        assert!(moving(8));
        assert!(!moving(30));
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
