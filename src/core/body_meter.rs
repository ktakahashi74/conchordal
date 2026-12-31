//! A moving body that follows heard attacks. Candidate. A Voice has one when the
//! score asks with `move_along()` and takes its turns when a part of it arrives.
//! The listener of the research build observes with another.
//!
//! The Manifesto places rhythm between neural rhythm and the body's own
//! oscillation. The neural side here is a gradient of resonators that follow the
//! heard attacks, as in `attack_rhythm`. The body is a chain of parts from slow to
//! fast. Each part has a natural rate, can be tuned within a reach around it and
//! keeps moving for a few of its own cycles. The moving parts take levels of one
//! ladder, a ratio of two or three apart, and a part rests when no level is within
//! its reach. The body can therefore only take the levels that its parts reach
//! together: its structure decides the hierarchy of the beat.
//!
//! Two quantities are kept apart for each part. `support` is how regularly the
//! heard attacks recur at its rate. `motion` is how much the part moves. An
//! attack pushes a part that expected it: the earlier attacks placed its level,
//! or they placed a faster part that arrives at the same time. Neighbors carry a
//! part along, and its motion fades over its own cycles. An even pulse therefore
//! moves the part at its rate and, unheard, the slower parts that group it in
//! twos or threes. An even pulse does not say which pulse begins a group: the body
//! does, and the part that carries most of the movement keeps to it. A lighter
//! part that starts again falls in with it. Where some attacks are bigger than
//! the others at one place of a group, as when several Voices enter together, a
//! part arrives with those. Attacks that nothing expected leave the body still.
//!
//! A body may also sway on its own. Its heaviest moving part then keeps a share
//! of its movement up without the sound, for as long as the attacks are
//! remembered, and the lighter parts are carried along. The sound still decides
//! its rate and where it arrives, and adds to it. The share is the stance of the
//! listener, from waiting for the sound at 0 to moving along at 1.
//!
//! A part also has a weight, the share of the body that its movement carries.
//! `felt` is the motion times the weight. Most of the felt movement is in the
//! heaviest part that reaches a level, far below the rate of the pulse.
//!
//! Slower levels of the meter in the heavier parts of the body is the hypothesis
//! of Toiviainen, Luck and Thompson (2010). Burger et al. (2014) found the levels
//! divided by the direction of movement more than by the part, so a part here is
//! better read as a way of moving. The fit and every constant are engineering
//! values.

use super::attack_rhythm::{MEMORY_CYCLES, Resonator};
use std::f64::consts::TAU as TURN;

/// Rates of whole cycles from 8 s down to 125 ms.
const LOW_HZ: f64 = 0.125;
const WHOLE_BODY_HZ: f64 = 0.4;
pub(crate) const MEMORY_SEC: f64 = MEMORY_CYCLES / WHOLE_BODY_HZ;
const PER_OCTAVE: usize = 24;
const RATES: usize = 6 * PER_OCTAVE + 1;
/// A rate counts once attacks have been heard between these numbers of its cycles apart.
const SEEN_CYCLES: [f64; 2] = [0.5, 1.0];
/// How far a part can be tuned from its natural rate, in octaves.
const REACH_OCT: f64 = 0.6;
/// Width of the ease of moving a part away from its natural rate, in octaves.
const EASE_OCT: f64 = 0.4;
/// Ease counts this much without support, so an unheard part moves near its natural rate.
const LEAN: f64 = 0.05;
/// A part that the sound moves resists a change of level by this much of its motion
/// times its support. A part that is only carried along would be carried as well at
/// another level.
const INERTIA: f64 = 0.5;
/// Motion that one fully supported attack adds.
pub(crate) const PUSH: f64 = 0.5;
/// Share of a neighbor's motion that a part takes up.
const CARRY: f64 = 0.5;
/// Share of the phase error that a moving part corrects at an attack.
const PHASE_GAIN: f64 = 0.6;
/// Below this motion a part has no movement of its own to keep.
pub(crate) const STILL: f64 = 0.1;
pub(crate) const KEEP_CYCLES: f64 = 3.0;
/// Rates within this many octaves are the same level.
const SAME_OCT: f64 = 0.1;
/// Index steps between neighboring levels: a ratio of two, and nearly three.
const STEPS: [usize; 2] = [PER_OCTAVE, 38];
/// Each step of three in a ladder costs this much: the body groups in twos unless
/// the times of the attacks say three. Their sizes do not count here.
const THREE: f64 = 0.05;
/// From this agreement on, the sizes of the attacks say where a group begins.
/// Bodies that hear the same sound then come to the same place, while sizes that
/// agree less leave each body its own.
const MARKED: f64 = 0.3;
/// The usual size of an attack is taken over about this many attacks.
const USUAL: u32 = 8;
/// The gradient holds at most this many levels a ratio of two apart.
const LEVELS: usize = 7;
const PARTS: usize = 8;

/// One part of a body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Part {
    pub(crate) natural_hz: f64,
    /// Cycles of its own over which its motion fades.
    pub(crate) keep_cycles: f64,
    /// Share of the body that its movement carries, from 0 to 1.
    pub(crate) weight: f64,
}

/// Parts from slow to fast.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Body {
    pub(crate) parts: Vec<Part>,
}

impl Body {
    /// Whole body, leg, arm, hand and finger. The weights are the shares of the
    /// body mass in Dempster's segment table as given by Winter (2009), with about
    /// a thousandth for a finger. The whole body sways at about 0.4 Hz (Soames and
    /// Atha 1982 report 0.30 to 0.45 Hz for standing). The rates of the other parts,
    /// an octave apart above it, are engineering values.
    pub(crate) fn human() -> Self {
        Self {
            parts: [
                (WHOLE_BODY_HZ, 1.0),
                (0.8, 0.16),
                (1.6, 0.05),
                (3.2, 0.006),
                (6.4, 0.001),
            ]
            .into_iter()
            .map(|(natural_hz, weight)| Part {
                natural_hz,
                keep_cycles: KEEP_CYCLES,
                weight,
            })
            .collect(),
        }
    }

    /// The part whose natural rate is nearest `hz`.
    pub(crate) fn part_near(&self, hz: f64) -> usize {
        let away = |p: &Part| (p.natural_hz / hz).log2().abs();
        (0..self.parts.len())
            .min_by(|&a, &b| away(&self.parts[a]).total_cmp(&away(&self.parts[b])))
            .expect("a body has parts")
    }

    /// The same body with every natural rate multiplied by `rate`.
    #[cfg(test)]
    pub(crate) fn scaled(&self, rate: f64) -> Self {
        Self {
            parts: self
                .parts
                .iter()
                .map(|p| Part {
                    natural_hz: p.natural_hz * rate,
                    ..*p
                })
                .collect(),
        }
    }
}

/// What one part does now.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub(crate) struct Moving {
    /// Rate it is tuned to. Zero while it rests.
    pub(crate) hz: f64,
    /// Cycles since its last arrival, from 0 to 1.
    pub(crate) phase: f64,
    /// How much it moves, from 0 to 1.
    pub(crate) motion: f64,
    /// Its motion times its weight: its share of the felt movement.
    pub(crate) felt: f64,
    /// How regularly the heard attacks recur at its rate, from 0 to 1.
    pub(crate) support: f64,
    /// The part of its motion that the body keeps up on its own.
    pub(crate) own: f64,
    /// Its rate over the rate of the nearest slower part that moves, or 0 without one.
    pub(crate) ratio: u16,
}

impl Moving {
    pub(crate) fn tuned(&self) -> bool {
        self.hz > 0.0
    }
}

#[derive(Clone, Copy, Debug)]
struct Rate {
    hz: f64,
    resonator: Resonator,
    /// Cycles between the attacks it remembers, up to the count that makes it seen.
    span: f64,
}

impl Rate {
    fn observe(&mut self, gap: f64) {
        let cycles = self.hz * gap;
        // After twice its memory the earlier attacks no longer count.
        self.span = if cycles > 2.0 * MEMORY_CYCLES {
            0.0
        } else {
            (self.span + cycles).min(SEEN_CYCLES[1])
        };
        self.resonator.observe(self.hz, gap);
    }

    /// Phase agreement of the attacks. Attacks within a fraction of a cycle say
    /// nothing about a recurrence at this rate.
    fn support(&self) -> f64 {
        let [from, to] = SEEN_CYCLES;
        let x = ((self.span - from) / (to - from)).clamp(0.0, 1.0);
        self.resonator.support() * x * x * (3.0 - 2.0 * x)
    }

    /// Where the latest attack falls in the cycle that the attacks mark, from 0 to 1.
    fn phase(&self) -> f64 {
        let [re, im] = self.resonator.z;
        ((-im).atan2(re) / TURN).rem_euclid(1.0)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct BodyMeter {
    fs: f64,
    body: Body,
    /// How much the body moves on its own, from 0 to 1.
    sway: f64,
    gradient: Vec<Rate>,
    last_attack: Option<u64>,
    /// What the sizes of the attacks say at each rate of the gradient. An attack
    /// bigger than usual counts for its place in the cycle, a smaller one against it.
    sized: Vec<Resonator>,
    last_sized: Option<u64>,
    /// The usual size of an attack, and the number of attacks it was taken over.
    usual: (f64, u32),
    /// The rate of the gradient that each part is tuned to.
    level: [Option<usize>; PARTS],
    now: u64,
    parts: Vec<Moving>,
    /// Scratch: the parts before a step, and what each part gains at each rate.
    before: Vec<Moving>,
    gain: Vec<f64>,
}

/// How one part meets an attack.
#[derive(Clone, Copy, Debug, Default)]
struct Met {
    /// Where the attack falls in the cycle that the attacks mark at the part's rate.
    phase: f64,
    /// Where it falls in the part's own movement.
    at: f64,
    /// Support that the earlier attacks gave the level, if the part keeps it.
    expected: f64,
    kept: bool,
}

pub(crate) fn wrap_half(cycles: f64) -> f64 {
    cycles - cycles.round()
}

fn same_level(a: f64, b: f64) -> bool {
    (a / b).log2().abs() < SAME_OCT
}

/// Whether the slower part `lead` carries more of the movement than `part`, which
/// then falls in with it.
fn leads(lead: &Moving, part: &Moving) -> bool {
    lead.motion >= STILL && lead.felt > part.felt
}

/// The phase at which each part arrives together with the others, or none for
/// the part that the sound places best and where the sound places no part.
///
/// Slower than that part, every arrival is an arrival of the faster neighbor. The
/// regularity of the sound does not say which of those. A part arrives with the
/// attacks that were bigger than usual where their sizes mark a place (`marked`).
/// Otherwise it keeps its own, unless a slower part that carries more of the
/// movement arrives at another. Faster than that part,
/// a part arrives with every arrival of its slower neighbor. The sound holds a
/// part by its support, and the next part arrives with it where it is held.
fn arrivals(parts: &[Moving], marked: &[Option<f64>; PARTS]) -> [Option<f64>; PARTS] {
    let mut target = [None; PARTS];
    let anchor = (0..parts.len())
        .filter(|&i| parts[i].tuned() && parts[i].support > 0.0)
        .max_by(|&a, &b| parts[a].support.total_cmp(&parts[b].support));
    let Some(anchor) = anchor else {
        return target;
    };
    // Where a part ends up between its own phase and `to`.
    let held = |me: &Moving, to: f64| me.phase + (1.0 - me.support) * wrap_half(to - me.phase);
    let (mut faster, mut at) = (&parts[anchor], parts[anchor].phase);
    for i in (0..anchor).rev().filter(|&i| parts[i].tuned()) {
        let me = &parts[i];
        let ratio = (faster.hz / me.hz).round();
        let slower = parts[..i].iter().rev().find(|p| p.tuned());
        let near = match (marked[i], slower) {
            (Some(place), _) => place,
            (None, Some(lead)) if leads(lead, me) => {
                held(me, (me.hz / lead.hz).round() * lead.phase)
            }
            _ => me.phase,
        };
        let first = at / ratio;
        let to = (first + ((near - first) * ratio).round() / ratio).rem_euclid(1.0);
        target[i] = Some(to);
        (faster, at) = (me, held(me, to).rem_euclid(1.0));
    }
    let (mut slower, mut at) = (&parts[anchor], parts[anchor].phase);
    for i in (anchor + 1..parts.len()).filter(|&i| parts[i].tuned()) {
        let me = &parts[i];
        let to = ((me.hz / slower.hz).round() * at).rem_euclid(1.0);
        target[i] = Some(to);
        (slower, at) = (me, held(me, to).rem_euclid(1.0));
    }
    target
}

impl BodyMeter {
    pub(crate) fn new(fs: usize, body: Body) -> Self {
        let count = body.parts.len();
        assert!((1..=PARTS).contains(&count));
        Self {
            fs: fs as f64,
            sway: 0.0,
            parts: vec![Moving::default(); count],
            before: vec![Moving::default(); count],
            gain: vec![0.0; count * RATES],
            body,
            gradient: (0..RATES)
                .map(|i| Rate {
                    hz: LOW_HZ * (i as f64 / PER_OCTAVE as f64).exp2(),
                    resonator: Resonator::default(),
                    span: 0.0,
                })
                .collect(),
            last_attack: None,
            sized: vec![Resonator::default(); RATES],
            last_sized: None,
            usual: (0.0, 0),
            level: [None; PARTS],
            now: 0,
        }
    }

    /// The same body swaying on its own by `sway`, from 0 to 1.
    pub(crate) fn swaying(mut self, sway: f64) -> Self {
        self.sway = sway.clamp(0.0, 1.0);
        self
    }

    #[cfg(any(test, feature = "research"))]
    pub(crate) fn parts(&self) -> &[Moving] {
        &self.parts
    }

    /// When `part` arrives next, at or after `after`, and the length of its cycle,
    /// both in frames. None while it rests or is still.
    pub(crate) fn next_arrival(&self, part: usize, after: f64) -> Option<(f64, f64)> {
        let part = self
            .parts
            .get(part)
            .filter(|p| p.tuned() && p.motion >= STILL)?;
        let period = self.fs / part.hz;
        let next = self.now as f64 + (1.0 - part.phase).rem_euclid(1.0) * period;
        Some((
            next + ((after - next) / period).ceil().max(0.0) * period,
            period,
        ))
    }

    /// How much of the felt movement arrives together with `part` at `at` frames,
    /// over its mean at the arrivals of `part`. One while `part` rests or is still.
    pub(crate) fn arriving(&self, part: usize, at: f64) -> f64 {
        let Some(me) = (self.parts.get(part)).filter(|p| p.tuned() && p.motion >= STILL) else {
            return 1.0;
        };
        let ahead = (at - self.now as f64) / self.fs;
        let (mut here, mut mean) = (0.0, 0.0);
        for p in self.parts.iter().filter(|p| p.tuned()) {
            let with = |phase: f64| (TURN * phase).cos().max(0.0);
            here += p.felt * with(p.phase + p.hz * ahead);
            // A slower part arrives with one in every few arrivals of `part`.
            let every = (me.hz / p.hz).round().max(1.0);
            mean += p.felt
                * (0..every as usize)
                    .map(|k| with(k as f64 / every))
                    .sum::<f64>()
                / every;
        }
        if mean > 0.0 { here / mean } else { 1.0 }
    }

    /// Let the parts move on to `tick` without a new attack.
    pub(crate) fn advance(&mut self, tick: u64) {
        if tick <= self.now {
            return;
        }
        let dt = (tick - self.now) as f64 / self.fs;
        self.now = tick;
        // The heaviest moving part sways on its own while the attacks are remembered.
        let since = self
            .last_attack
            .filter(|_| self.sway > 0.0)
            .map(|t| tick.saturating_sub(t) as f64 / self.fs);
        let heaviest = (0..self.parts.len())
            .filter(|&i| self.parts[i].tuned())
            .max_by(|&a, &b| {
                self.body.parts[a]
                    .weight
                    .total_cmp(&self.body.parts[b].weight)
            });
        for (i, (part, moving)) in self.body.parts.iter().zip(&mut self.parts).enumerate() {
            if moving.tuned() {
                moving.phase = (moving.phase + moving.hz * dt).rem_euclid(1.0);
                moving.own = match since {
                    Some(since) if heaviest == Some(i) => {
                        self.sway * (-moving.hz * since / MEMORY_CYCLES).exp()
                    }
                    _ => 0.0,
                };
                // It fades to what it keeps up, and takes that up within about a cycle.
                let cycles = if moving.motion >= moving.own {
                    part.keep_cycles
                } else {
                    1.0
                };
                moving.motion =
                    moving.own + (moving.motion - moving.own) * (-moving.hz * dt / cycles).exp();
            }
        }
        self.carry(dt);
        self.weigh();
    }

    fn weigh(&mut self) {
        for (part, moving) in self.body.parts.iter().zip(&mut self.parts) {
            moving.felt = part.weight * moving.motion;
        }
    }

    /// The part that the sound places best anchors the others: each arrives
    /// together with its neighbor on that side as far as the sound does not place
    /// it. A part also takes up the movement of a neighbor that moves more.
    fn carry(&mut self, dt: f64) {
        self.before.clone_from(&self.parts);
        let marked = self.marked();
        let before = &self.before;
        let target = arrivals(before, &marked);
        for (i, me) in self.parts.iter_mut().enumerate() {
            if !me.tuned() {
                continue;
            }
            let slower = before[..i].iter().rev().find(|p| p.tuned());
            let faster = before[i + 1..].iter().find(|p| p.tuned());
            // It is taken up within about one cycle of its own.
            let take = 1.0 - (-me.hz * dt).exp();
            if let Some(target) = target[i] {
                let pull = if me.motion < STILL {
                    1.0
                } else {
                    take * (1.0 - me.support)
                };
                me.phase = (me.phase + pull * wrap_half(target - me.phase)).rem_euclid(1.0);
            }
            let moves = match (slower, faster) {
                (Some(a), Some(b)) => Some(if a.motion >= b.motion { a } else { b }),
                (a, b) => a.or(b),
            };
            if let Some(lead) = moves.filter(|p| CARRY * p.motion > me.motion) {
                me.motion += (CARRY * lead.motion - me.motion) * take;
            }
        }
    }

    /// The attack heard at `tick` grew to `size`, which is known a little after it.
    /// An attack as big as the others says nothing.
    pub(crate) fn weigh_attack(&mut self, tick: u64, size: f64) {
        let gap = self
            .last_sized
            .map_or(0.0, |t| tick.saturating_sub(t) as f64 / self.fs);
        self.last_sized = Some(tick);
        let (usual, count) = self.usual;
        let excess = if count == 0 { 0.0 } else { size - usual };
        let count = (count + 1).min(USUAL);
        self.usual = (usual + (size - usual) / f64::from(count), count);
        for (rate, sized) in self.gradient.iter().zip(&mut self.sized) {
            sized.observe_weighted(rate.hz, gap, excess);
        }
    }

    /// The phase that each part has now if it arrives with the attacks that were
    /// bigger than usual, where their sizes agree on a place.
    fn marked(&self) -> [Option<f64>; PARTS] {
        let mut marked = [None; PARTS];
        let Some(last) = self.last_sized else {
            return marked;
        };
        let since = self.now.saturating_sub(last) as f64 / self.fs;
        for ((part, level), marked) in self.parts.iter().zip(self.level).zip(&mut marked) {
            let Some(sized) = level.filter(|_| part.tuned()).map(|i| &self.sized[i]) else {
                continue;
            };
            if sized.support().sqrt() >= MARKED {
                // Where the latest of those attacks fell in the cycle that they mark.
                let [re, im] = sized.z;
                let at = (-im).atan2(re) / TURN;
                *marked = Some((at + part.hz * since).rem_euclid(1.0));
            }
        }
        marked
    }

    /// A heard attack at `tick`.
    pub(crate) fn observe(&mut self, tick: u64) {
        self.advance(tick);
        let gap = self
            .last_attack
            .map_or(0.0, |t| tick.saturating_sub(t) as f64 / self.fs);
        self.last_attack = Some(tick);
        for rate in &mut self.gradient {
            rate.observe(gap);
        }
        let levels = self.fit();
        self.level = levels;
        // The attack may have begun before the time the parts have reached.
        let back = self.now.saturating_sub(tick) as f64 / self.fs;
        let count = self.parts.len();
        let mut met = [Met::default(); PARTS];
        let mut slower_hz = 0.0;
        for ((moving, level), met) in self.parts.iter_mut().zip(levels).zip(&mut met) {
            let Some(rate) = level.map(|index| &self.gradient[index]) else {
                *moving = Moving::default();
                continue;
            };
            let kept = moving.tuned() && same_level(rate.hz, moving.hz);
            if !kept {
                // A new movement starts from half of the old one.
                moving.motion *= 0.5;
            }
            *met = Met {
                phase: rate.phase(),
                at: (moving.phase - moving.hz * back).rem_euclid(1.0),
                expected: if kept { moving.support } else { 0.0 },
                kept,
            };
            moving.hz = rate.hz;
            moving.support = rate.support();
            moving.ratio = if slower_hz > 0.0 {
                (rate.hz / slower_hz).round() as u16
            } else {
                0
            };
            slower_hz = rate.hz;
        }
        self.weigh();
        self.before.clone_from(&self.parts);
        // From fast to slow. An attack pushes a part that expected it: one that the
        // earlier attacks placed, or that arrives together with a faster such part.
        let mut placed = 0.0_f64;
        for (i, (moving, met)) in (self.parts.iter_mut().zip(&met[..count]).enumerate()).rev() {
            if !moving.tuned() {
                continue;
            }
            // A still part falls in with a slower part that moves, if there is one.
            let led = (self.before[..i].iter().rev().find(|p| p.tuned()))
                .is_some_and(|lead| leads(lead, moving));
            let starts = moving.support <= 0.0 && moving.motion < STILL && placed > 0.0 && !led;
            let toward = if moving.support > 0.0 {
                let gain = if met.kept && moving.motion >= STILL {
                    PHASE_GAIN * moving.support.sqrt()
                } else {
                    1.0
                };
                gain * wrap_half(met.phase - met.at)
            } else if starts {
                // A still part starts with an attack that a faster part expected.
                wrap_half(-met.at)
            } else {
                0.0
            };
            // Only a push that goes with the movement adds to it.
            let with = if starts {
                1.0
            } else if met.kept {
                (TURN * met.at).cos().max(0.0)
            } else {
                0.0
            };
            moving.motion = (moving.motion + PUSH * met.expected.max(placed) * with).min(1.0);
            placed = placed.max(met.expected * with);
            let at_attack = (met.at + toward).rem_euclid(1.0);
            moving.phase = (at_attack + moving.hz * back).rem_euclid(1.0);
        }
        self.weigh();
    }

    /// A rate for each part, or rest. The rates lie on one ladder of levels a ratio
    /// of two or three apart, in the order of the parts, and are the ones that the
    /// heard attacks support best where the parts move with ease.
    fn fit(&mut self) -> [Option<usize>; PARTS] {
        let count = self.body.parts.len();
        for (p, (part, now)) in self.body.parts.iter().zip(&self.parts).enumerate() {
            for (rate, gain) in self.gradient.iter().zip(&mut self.gain[p * RATES..]) {
                let away = (rate.hz / part.natural_hz).log2();
                *gain = if away.abs() > REACH_OCT {
                    f64::NEG_INFINITY
                } else {
                    let ease = (-0.5 * (away / EASE_OCT).powi(2)).exp();
                    let held = if now.tuned() && same_level(rate.hz, now.hz) {
                        INERTIA * now.motion * now.support
                    } else {
                        0.0
                    };
                    (rate.support() + LEAN) * ease + held
                };
            }
        }
        // A ladder that starts above this could take one more level below.
        let lowest = self
            .gain
            .iter()
            .position(|g| g.is_finite())
            .map_or(0, |i| i % RATES);
        let mut best = (f64::NEG_INFINITY, [None; PARTS]);
        let mut ladder = [0usize; LEVELS];
        for base in lowest..(lowest + STEPS[1]).min(RATES) {
            ladder[0] = base;
            self.climb(&mut ladder, 1, count, &mut best);
        }
        best.1
    }

    /// Extend the ladder upward in every way and score each full ladder.
    fn climb(
        &self,
        ladder: &mut [usize; LEVELS],
        levels: usize,
        count: usize,
        best: &mut (f64, [Option<usize>; PARTS]),
    ) {
        let top = ladder[levels - 1];
        if levels == LEVELS || top + STEPS[0] >= RATES {
            self.assign(&ladder[..levels], count, best);
            return;
        }
        for step in STEPS {
            if top + step < RATES {
                ladder[levels] = top + step;
                self.climb(ladder, levels + 1, count, best);
            }
        }
    }

    /// Give the levels of one ladder to the parts in order. A part may rest and a
    /// level may stay empty.
    fn assign(&self, ladder: &[usize], count: usize, best: &mut (f64, [Option<usize>; PARTS])) {
        // total[p][k]: the most that parts p.. gain from levels k.. .
        let mut total = [[0.0_f64; LEVELS + 1]; PARTS + 1];
        let gain = |p: usize, k: usize| self.gain[p * RATES + ladder[k]];
        for p in (0..count).rev() {
            for k in (0..ladder.len()).rev() {
                total[p][k] = total[p + 1][k]
                    .max(total[p][k + 1])
                    .max(gain(p, k) + total[p + 1][k + 1]);
            }
        }
        let threes = ladder
            .windows(2)
            .filter(|w| w[1] - w[0] == STEPS[1])
            .count();
        let score = total[0][0] - THREE * threes as f64;
        if score <= best.0 {
            return;
        }
        let mut chosen = [None; PARTS];
        let (mut p, mut k) = (0, 0);
        while p < count && k < ladder.len() {
            if total[p][k] == gain(p, k) + total[p + 1][k + 1] {
                chosen[p] = Some(ladder[k]);
                (p, k) = (p + 1, k + 1);
            } else if total[p][k] == total[p][k + 1] {
                k += 1;
            } else {
                p += 1;
            }
        }
        *best = (score, chosen);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: usize = 48_000;

    fn tick(sec: f64) -> u64 {
        (sec * FS as f64).round() as u64
    }

    /// The body after hearing `times` and moving on to `until`.
    #[test]
    fn more_of_the_body_arrives_with_every_fourth_pulse_than_with_the_others() {
        let meter = heard(Body::human(), &every(0.5, 12), 5.6);
        // Eight arrivals of the arm, the part that the pulse moves.
        let (first, period) = meter.next_arrival(2, tick(5.6) as f64).unwrap();
        let with: Vec<f64> = (0..8)
            .map(|k| meter.arriving(2, first + k as f64 * period))
            .collect();
        let mean = with.iter().sum::<f64>() / 8.0;
        assert!((mean - 1.0).abs() < 0.05, "{with:?}");
        // The whole body arrives with one pulse in four, the leg with one in two.
        let (whole, _) = meter.next_arrival(0, tick(5.6) as f64).unwrap();
        let head = ((whole - first) / period).round() as usize % 4;
        for (k, share) in with.iter().enumerate() {
            match (k + 4 - head) % 4 {
                0 => assert!(*share > 2.5, "{k}: {with:?}"),
                2 => assert!((0.2..1.0).contains(share), "{k}: {with:?}"),
                _ => assert!(*share < 0.2, "{k}: {with:?}"),
            }
        }
        // A part that does not move says nothing.
        assert_eq!(BodyMeter::new(FS, Body::human()).arriving(2, 0.0), 1.0);
    }

    /// A pulse of 0.5 s in which every fourth attack, from attack `first` on, is
    /// `size` times as big as the others. The body hears the sizes or only the times.
    fn accented(first: usize, size: f64, sized: bool, until: f64) -> BodyMeter {
        let mut meter = BodyMeter::new(FS, Body::human());
        for step in 0..=(until * 100.0).round() as u64 {
            if step % 50 == 0 {
                let at = tick(step as f64 / 100.0);
                meter.observe(at);
                let big = (step / 50) as usize % 4 == first;
                if sized {
                    meter.weigh_attack(at, if big { size } else { 1.0 });
                }
            }
            meter.advance(tick(step as f64 / 100.0));
        }
        meter
    }

    #[test]
    fn the_whole_body_arrives_with_the_attacks_that_are_bigger_than_the_others() {
        // Left to itself, the whole body arrives with one pulse in four.
        let own = accented(0, 1.0, false, 24.0);
        let place = |meter: &BodyMeter| (4.0 * meter.parts()[0].phase).round() as usize % 4;
        assert!((own.parts()[0].hz - 0.5).abs() < 0.02, "{:?}", own.parts());
        // Sizes that are all the same change nothing.
        assert_eq!(accented(0, 1.0, true, 24.0).parts(), own.parts());
        // Wherever the bigger attacks fall, the whole body comes to arrive with them:
        // 24 s is an attack at place 0 of the count, so place `first` was `first` ago.
        for first in 0..4 {
            let meter = accented(first, 2.0, true, 24.0);
            let parts = meter.parts();
            assert!(parts[0].motion > 0.5, "{first}: {parts:?}");
            assert_eq!(place(&meter), (4 - first) % 4, "{first}: {parts:?}");
            assert!(
                wrap_half(4.0 * parts[0].phase).abs() < 0.1,
                "{first}: {parts:?}"
            );
            // The leg arrives with every second pulse, the bigger ones among them.
            assert!(
                wrap_half(parts[1].phase - 2.0 * parts[0].phase).abs() < 0.05,
                "{first}: {parts:?}"
            );
        }
    }

    fn heard(body: Body, times: &[f64], until: f64) -> BodyMeter {
        let mut meter = BodyMeter::new(FS, body);
        let mut next = times.iter().peekable();
        // The body moves on in steps of 10 ms, as it would between hops.
        for step in 0..=(until * 100.0).round() as u64 {
            let now = step as f64 / 100.0;
            while let Some(&t) = next.next_if(|&&t| t <= now) {
                meter.observe(tick(t));
            }
            meter.advance(tick(now));
        }
        meter
    }

    fn every(period: f64, count: usize) -> Vec<f64> {
        (0..count).map(|k| period * k as f64).collect()
    }

    fn leader(meter: &BodyMeter) -> usize {
        let parts = meter.parts();
        (0..parts.len())
            .max_by(|&a, &b| parts[a].felt.total_cmp(&parts[b].felt))
            .unwrap()
    }

    #[test]
    fn a_sparse_sound_moves_the_whole_body_first() {
        // Entries 2.4 s apart. The third is the first that the body expected.
        let meter = heard(Body::human(), &every(2.4, 3), 4.9);
        let parts = meter.parts();
        assert_eq!(leader(&meter), 0, "{parts:?}");
        assert!((parts[0].hz - 1.0 / 2.4).abs() < 0.02, "{parts:?}");
        assert!(
            parts[0].motion > 0.15 && parts[0].support > 0.5,
            "{parts:?}"
        );
        let meter = heard(Body::human(), &every(2.4, 4), 7.3);
        assert!(meter.parts()[0].motion > 0.4, "{:?}", meter.parts());
        // The faster parts are in the chain but move less, a cycle of the body later.
        let later = heard(Body::human(), &every(2.4, 4), 7.2 + 2.3);
        let parts = later.parts();
        assert!(
            parts[2].tuned() && parts[2].motion < 0.6 * parts[0].motion,
            "{parts:?}"
        );
    }

    #[test]
    fn an_even_pulse_moves_the_heavier_parts_unheard_in_groups_of_two() {
        let meter = heard(Body::human(), &every(0.5, 12), 5.6);
        let parts = meter.parts();
        // The arm moves with the pulse and the sound supports it.
        assert!(
            (parts[2].hz - 2.0).abs() < 0.07 && parts[2].motion > 0.8 && parts[2].support > 0.8,
            "{parts:?}"
        );
        // The body nests in twos when the sound does not say.
        assert_eq!([parts[1].ratio, parts[2].ratio], [2, 2], "{parts:?}");
        for slow in &parts[..2] {
            assert!(slow.support < 0.05 && slow.motion > 0.5, "{parts:?}");
        }
        // Most of the felt movement is the whole body's, at a quarter of the pulse.
        assert_eq!(leader(&meter), 0, "{parts:?}");
        assert!((parts[0].hz - 0.5).abs() < 0.02, "{parts:?}");
        // It arrives with a pulse, every fourth one.
        let arrived = 5.6 - parts[0].phase / parts[0].hz;
        assert!(wrap_half(arrived / 0.5).abs() < 0.1, "{parts:?}");
    }

    #[test]
    fn unrelated_attacks_leave_the_body_almost_still() {
        let (mut seed, mut t, mut times) = (7, 0.0, Vec::new());
        for _ in 0..60 {
            let u = crate::core::float::splitmix64_next(&mut seed) as f64 / u64::MAX as f64;
            t += 0.08 - 0.6 * (1.0 - u).ln();
            times.push(t);
        }
        let mut meter = BodyMeter::new(FS, Body::human());
        let (mut sum, mut count) = (0.0, 0.0);
        for &t in &times {
            meter.observe(tick(t));
            if t > 8.0 {
                sum += meter.parts().iter().map(|p| p.motion).fold(0.0, f64::max);
                count += 1.0;
            }
        }
        assert!(sum / count < 0.3, "{}", sum / count);
    }

    #[test]
    fn the_movement_goes_on_when_the_sound_stops() {
        let times = every(2.4, 5);
        let stop = *times.last().unwrap();
        let meter = heard(Body::human(), &times, stop + 4.8);
        let body = meter.parts()[0];
        // Two cycles later it still moves, and it arrives where the next entry would be.
        assert!(body.motion > 0.3, "{body:?}");
        assert!(wrap_half(body.phase).abs() < 0.05, "{body:?}");
        let gone = heard(Body::human(), &times, stop + 60.0);
        assert!(gone.parts()[0].motion < 0.02);
    }

    #[test]
    fn the_whole_body_takes_the_level_of_a_pulse_nearest_its_own_rate() {
        // Pulses of 1.03 s, 0.62 s and 0.4 s are felt in groups of two, four and eight:
        // about 2.1 s, 2.5 s and 3.2 s.
        for (period, group) in [(1.03, 2.0), (0.62, 4.0), (0.4, 8.0)] {
            let meter = heard(Body::human(), &every(period, 40), 39.0 * period + 0.1);
            let parts = meter.parts();
            assert_eq!(leader(&meter), 0, "{period}: {parts:?}");
            let felt = 1.0 / (period * group);
            assert!(
                (parts[0].hz / felt).log2().abs() < 0.04,
                "{period}: {parts:?}"
            );
            assert!(
                parts[0].motion > 0.5 && parts[0].support < 0.05,
                "{period}: {parts:?}"
            );
        }
    }

    #[test]
    fn a_body_of_another_size_takes_the_same_pulse_at_another_level() {
        // One pulse a second: this body sways every two pulses, one half as large (rates
        // doubled) every pulse, and one twice as large every four.
        let times = every(1.0, 16);
        for (rate, hz) in [(1.0, 0.5), (2.0, 1.0), (0.5, 0.25)] {
            let meter = heard(Body::human().scaled(rate), &times, 15.1);
            let parts = meter.parts();
            assert_eq!(leader(&meter), 0, "{rate}: {parts:?}");
            assert!((parts[0].hz / hz).log2().abs() < 0.04, "{rate}: {parts:?}");
        }
    }

    #[test]
    fn a_fast_pulse_moves_a_light_part_and_is_felt_far_below_its_rate() {
        // Four pulses a second move the hand fully. Most of the felt movement is the
        // whole body's, every eighth pulse.
        let times = every(0.25, 48);
        let meter = heard(Body::human(), &times, 11.8);
        let parts = meter.parts();
        assert!(
            (parts[3].hz - 4.0).abs() < 0.15 && parts[3].motion > 0.8 && parts[3].support > 0.8,
            "{parts:?}"
        );
        assert_eq!(leader(&meter), 0, "{parts:?}");
        assert!(
            (parts[0].hz - 0.5).abs() < 0.02 && parts[0].support < 0.05,
            "{parts:?}"
        );
    }

    #[test]
    fn the_sound_decides_a_grouping_in_threes() {
        // Long and short: entries at 0 and 2 of every 3 units of 0.4 s.
        let times: Vec<f64> = (0..14)
            .flat_map(|k| [1.2 * f64::from(k), 1.2 * f64::from(k) + 0.8])
            .collect();
        let meter = heard(Body::human(), &times, 16.5);
        let parts = meter.parts();
        // The leg takes the cycle of 1.2 s and a lighter part the unit of 0.4 s, three
        // to the cycle. The whole body takes two cycles.
        assert!((parts[1].hz - 1.0 / 1.2).abs() < 0.03, "{parts:?}");
        let unit = parts.iter().find(|p| (p.hz - 2.5).abs() < 0.08);
        assert!(unit.is_some_and(|p| p.ratio == 3), "{parts:?}");
        assert!((parts[0].hz - 1.0 / 2.4).abs() < 0.02, "{parts:?}");
        assert_eq!(leader(&meter), 0, "{parts:?}");
    }

    /// The body after hearing `times` while it sways on its own by `sway`.
    fn swayed(sway: f64, times: &[f64], until: f64) -> BodyMeter {
        let mut meter = BodyMeter::new(FS, Body::human()).swaying(sway);
        let mut next = times.iter().peekable();
        for step in 0..=(until * 100.0).round() as u64 {
            let now = step as f64 / 100.0;
            while let Some(&t) = next.next_if(|&&t| t <= now) {
                meter.observe(tick(t));
            }
            meter.advance(tick(now));
        }
        meter
    }

    #[test]
    fn a_body_that_sways_on_its_own_starts_with_two_sounds_and_goes_on() {
        // Two sounds a second apart and nothing more. The waiting body stays still.
        let waiting = swayed(0.0, &[0.0, 1.0], 4.0);
        assert!(waiting.parts()[0].motion < 0.05, "{:?}", waiting.parts());
        // The swaying body takes twice the interval and arrives with the sounds that
        // would follow: at 2 s and at 4 s.
        let meter = swayed(1.0, &[0.0, 1.0], 4.0);
        let body = meter.parts()[0];
        assert!(
            (body.hz - 0.5).abs() < 0.02 && body.motion > 0.6,
            "{body:?}"
        );
        assert!(wrap_half(body.phase).abs() < 0.08, "{body:?}");
        // The lighter parts divide its cycle and are carried along.
        let parts = meter.parts();
        assert_eq!([parts[1].ratio, parts[2].ratio], [2, 2], "{parts:?}");
        assert!(parts[1].motion > 0.2 && parts[2].motion > 0.05, "{parts:?}");
        // It stops when the sounds are forgotten.
        let later = swayed(1.0, &[0.0, 1.0], 80.0);
        assert!(later.parts()[0].motion < 0.05, "{:?}", later.parts());
    }

    #[test]
    fn sounds_that_nothing_expected_add_little_to_a_sway() {
        let (mut seed, mut t, mut times) = (7, 0.0, Vec::new());
        for _ in 0..60 {
            let u = crate::core::float::splitmix64_next(&mut seed) as f64 / u64::MAX as f64;
            t += 0.08 - 0.6 * (1.0 - u).ln();
            times.push(t);
        }
        // Scattered attacks against an even pulse of the same count.
        let added = |times: &[f64]| {
            let mut meter = BodyMeter::new(FS, Body::human()).swaying(0.5);
            let (mut sum, mut count) = (0.0, 0.0);
            for &t in times {
                meter.observe(tick(t));
                if t > 8.0 {
                    let body = meter.parts()[0];
                    sum += body.motion - body.own;
                    count += 1.0;
                }
            }
            sum / count
        };
        let scattered = added(&times);
        let even = added(&every(0.62, 60));
        assert!(
            scattered < 0.15 && even > 2.0 * scattered,
            "{scattered} {even}"
        );
    }

    /// When the whole body arrives between `from` and `until` while it hears `times`.
    fn whole_body_arrives(sway: f64, times: &[f64], from: f64, until: f64) -> Vec<f64> {
        let mut meter = BodyMeter::new(FS, Body::human()).swaying(sway);
        let mut next = times.iter().peekable();
        let (mut last, mut arrived) = (0.0, Vec::new());
        for step in 0..=(until * 100.0).round() as u64 {
            let now = step as f64 / 100.0;
            while let Some(&t) = next.next_if(|&&t| t <= now) {
                meter.observe(tick(t));
            }
            meter.advance(tick(now));
            let body = meter.parts()[0];
            if body.tuned() && body.phase < last - 0.5 && now >= from {
                arrived.push(now);
            }
            last = body.phase;
        }
        arrived
    }

    #[test]
    fn the_whole_body_keeps_its_place_when_a_lighter_part_starts_again() {
        // Attacks heard in the opening of the demo piece Entrances, seed 1. From 11 s
        // they lie on a pulse of 0.62 s with some pulses unheard and one early. The
        // leg comes to rest and starts again on the way.
        let times = [
            0.01, 0.96, 1.06, 5.17, 8.69, 9.33, 11.16, 11.83, 12.42, 13.67, 14.30, 14.93, 15.56,
            16.05, 17.30, 17.95, 19.80, 21.05, 22.91, 23.50,
        ];
        for sway in [0.0, 1.0] {
            let arrived = whole_body_arrives(sway, &times, 13.0, 24.0);
            // Every fourth pulse from the one at 11.16 s.
            for pulse in [13.67, 16.05, 21.05, 23.50] {
                assert!(
                    arrived.iter().any(|t| (t - pulse).abs() < 0.2),
                    "{sway} {pulse}: {arrived:?}"
                );
            }
            assert!(arrived.len() <= 5, "{sway}: {arrived:?}");
        }
    }

    #[test]
    fn a_swaying_body_comes_back_to_the_pulse_where_it_was() {
        // Twelve pulses, twelve left out, and the pulse again. The hand hears the
        // pulse again first, at twice its rate.
        let times: Vec<f64> = (0..40)
            .filter(|k| !(12..24).contains(k))
            .map(|k| 0.62 * f64::from(k))
            .collect();
        let arrived = whole_body_arrives(1.0, &times, 4.0, 24.0);
        // It arrives on every fourth pulse throughout, within 0.2 s.
        assert_eq!(arrived.len(), 8, "{arrived:?}");
        for t in &arrived {
            assert!(wrap_half(t / (4.0 * 0.62)).abs() < 0.08, "{arrived:?}");
        }
    }

    /// Unit tool, not a check: the body on series of attack times from a file.
    /// `BODY_REPLAY_IN` holds a JSON list of series in seconds. `BODY_REPLAY_OUT`
    /// receives, per series and every 50 ms of a minute, the time and each part's
    /// rate, phase, motion, felt movement, support and own motion.
    /// `BODY_REPLAY_SCALE` multiplies the natural rates of the body and
    /// `BODY_REPLAY_SWAY` sets how much it sways on its own.
    #[test]
    #[ignore = "needs BODY_REPLAY_IN and BODY_REPLAY_OUT"]
    fn replay() {
        let input = std::env::var("BODY_REPLAY_IN").unwrap();
        let output = std::env::var("BODY_REPLAY_OUT").unwrap();
        let scale = std::env::var("BODY_REPLAY_SCALE").map_or(1.0, |s| s.parse().unwrap());
        let sway = std::env::var("BODY_REPLAY_SWAY").map_or(0.0, |s| s.parse().unwrap());
        let series: Vec<Vec<f64>> =
            serde_json::from_str(&std::fs::read_to_string(input).unwrap()).unwrap();
        let mut out = Vec::with_capacity(series.len());
        for times in &series {
            let mut meter = BodyMeter::new(FS, Body::human().scaled(scale)).swaying(sway);
            let mut next = times.iter().peekable();
            let mut rows = Vec::new();
            for step in 0..=6000_u64 {
                let now = step as f64 / 100.0;
                while let Some(&t) = next.next_if(|&&t| t <= now) {
                    meter.observe(tick(t));
                }
                meter.advance(tick(now));
                if step.is_multiple_of(5) {
                    let mut row = vec![now];
                    for p in meter.parts() {
                        row.extend([p.hz, p.phase, p.motion, p.felt, p.support, p.own]);
                    }
                    rows.push(row);
                }
            }
            out.push(rows);
        }
        std::fs::write(output, serde_json::to_string(&out).unwrap()).unwrap();
    }
}
