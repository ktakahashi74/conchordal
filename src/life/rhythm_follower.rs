//! One Voice's use of the rhythm all of them hear. It moves only the attack that
//! is about to sound, never the body's own clock.

use crate::core::attack_rhythm::AttackRhythm;
use crate::core::onset::REFRACTORY_SEC;
use std::sync::Arc;

/// Existing rate at which a Voice updates what it remembers of its own actions.
const LEARNING: f64 = 0.1;

#[derive(Clone, Debug)]
pub(crate) struct HeardRhythm {
    pub(crate) shared: Arc<AttackRhythm>,
    pub(crate) weight: f32,
}

#[derive(Debug, Default)]
pub(crate) struct RhythmFollower {
    field: Option<HeardRhythm>,
    /// Remains set between hops, while the shared landscape is being updated.
    active: bool,
    /// Frames from this Voice's command to the attack the listener confirmed.
    lag: Option<f64>,
    checked: Option<u64>,
    planned_on: Option<u64>,
}

impl RhythmFollower {
    pub(crate) fn active(&self) -> bool {
        self.active
    }

    /// Any attack within half a cycle belongs to this turn of the body.
    pub(crate) fn reach(&self, period: f64) -> Option<f64> {
        self.active.then_some(0.5 * period)
    }

    pub(crate) fn listen(&mut self, field: Option<&HeardRhythm>, last_onset: Option<u64>, fs: f64) {
        self.field = field.cloned();
        self.active = field.is_some();
        // Learn how late this body is heard, so that it can sound on time.
        let (Some(field), Some(onset)) = (field, last_onset) else {
            return;
        };
        let Some(heard) = field.shared.last().filter(|h| *h >= onset) else {
            return;
        };
        if self.checked.replace(onset) == Some(onset) {
            return;
        }
        let lag = (heard - onset) as f64;
        if lag <= f64::from(REFRACTORY_SEC) * fs {
            let known = *self.lag.get_or_insert(lag);
            self.lag = Some(known + LEARNING * (lag - known));
        }
    }

    pub(crate) fn forget(&mut self) {
        self.field = None;
    }

    /// The body that moves with what all Voices heard, for the stance `sway`.
    pub(crate) fn body(&self, sway: f32) -> Option<&crate::core::body_meter::BodyMeter> {
        self.field.as_ref().and_then(|f| f.shared.body(sway))
    }

    /// Frames by which this Voice is heard after its command, as far as learned.
    pub(crate) fn lag(&self) -> f64 {
        self.lag.unwrap_or(0.0)
    }

    pub(crate) fn value(&self, at: f64) -> f32 {
        let heard = at + self.lag.unwrap_or(0.0);
        self.field
            .as_ref()
            .map_or(0.0, |f| f.weight * f.shared.value(heard))
    }

    /// Local maxima of this Voice's preference between two times, at the
    /// resolution of the shared landscape.
    pub(crate) fn peaks(&self, from: f64, to: f64) -> impl Iterator<Item = f64> + '_ {
        let step = self.field.as_ref().map_or(1.0, |f| f.shared.step());
        // Without a landscape every value is zero and there is no peak.
        let steps = ((to - from) / step).max(0.0) as usize * usize::from(self.field.is_some());
        let at = move |i: usize| from + i as f64 * step;
        (1..steps).filter_map(move |i| {
            let [before, here, after] = [i - 1, i, i + 1].map(|j| self.value(at(j)));
            (here > 0.0 && here > before && here >= after).then(|| at(i))
        })
    }

    pub(crate) fn planned(&mut self) {
        self.planned_on = self.field.as_ref().and_then(|f| f.shared.last());
    }

    /// A plan follows newly heard attacks until shortly before it sounds.
    pub(crate) fn reconsiders(&self, planned: f64, end: u64, fs: f64) -> bool {
        self.field
            .as_ref()
            .is_some_and(|f| f.shared.last() != self.planned_on)
            && planned - end as f64 > f64::from(REFRACTORY_SEC) * fs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::attack_rhythm::tests::heard;
    use crate::life::temporal_participation::MovingBody;
    use crate::life::temporal_participation::TemporalParticipation;

    const FS: f64 = 48_000.0;
    const HOP: u64 = 512;

    fn field() -> HeardRhythm {
        // Attacks every 0.5 s, the latest at 8 s.
        HeardRhythm {
            shared: Arc::new(heard((0..=16).map(|k| 0.5 * f64::from(k)))),
            weight: 1.0,
        }
    }

    /// Attack times of a body with a 1.3 s cycle over the next three seconds.
    fn attacks(field: Option<&HeardRhythm>) -> Vec<f64> {
        let start = 8 * FS as u64;
        let mut body = TemporalParticipation::new(FS as u32, 1.0 / 1.3, 1.0, start, 3, HOP);
        let mut out = vec![];
        for now in (start..start + 3 * FS as u64).step_by(HOP as usize) {
            body.listen_for_rhythm(field);
            while let Some(at) = body.candidate(now, now + HOP, true, None, None) {
                body.resolve(at, true);
                out.push(at as f64 / FS);
            }
        }
        out
    }

    fn off_beat(at: f64) -> f64 {
        (at / 0.5 - (at / 0.5).round()).abs() * 0.5
    }

    #[test]
    fn a_slower_body_joins_the_heard_rhythm_without_taking_its_rate() {
        let own = attacks(None);
        assert!(own.iter().any(|at| off_beat(*at) > 0.05), "{own:?}");
        let joined = attacks(Some(&field()));
        assert!(joined.iter().all(|at| off_beat(*at) < 0.02), "{joined:?}");
        // The number of turns belongs to the body, not to the rhythm.
        assert_eq!(joined.len(), own.len());
        for (a, b) in joined.iter().zip(&own) {
            assert!((a - b).abs() <= 0.65, "{joined:?} {own:?}");
        }
    }

    #[test]
    fn a_body_learns_how_late_it_is_heard_and_plans_for_it() {
        let shared = field();
        let last = shared.shared.last().unwrap();
        let mut follower = RhythmFollower::default();
        // This Voice's own attack took 30 ms to be heard.
        follower.listen(Some(&shared), Some(last - 1440), FS);
        assert_eq!(follower.lag, Some(1440.0));
        let next = last as f64 + 0.5 * FS;
        let peak = follower.peaks(next - 0.2 * FS, next + 0.2 * FS).next();
        assert!((peak.unwrap() - (next - 1440.0)).abs() < 240.0, "{peak:?}");
        // One attack is one observation, and a distant one belongs to others.
        follower.listen(Some(&shared), Some(last - 1440), FS);
        follower.listen(Some(&shared), Some(last - 9600), FS);
        assert_eq!(follower.lag, Some(1440.0));
    }

    #[test]
    fn a_plan_is_reconsidered_only_on_new_evidence_and_with_time_left() {
        let mut follower = RhythmFollower::default();
        follower.listen(Some(&field()), None, FS);
        follower.planned();
        assert!(!follower.reconsiders(1e6, 0, FS));
        let mut more = field();
        more.shared = Arc::new(heard((0..=17).map(|k| 0.5 * f64::from(k))));
        follower.listen(Some(&more), None, FS);
        assert!(follower.reconsiders(1e6, 0, FS));
        assert!(!follower.reconsiders(1e6, 1_000_000 - 2000, FS));
    }

    /// Attack times of a Voice with a 1.3 s cycle while a pulse of 0.5 s is heard as
    /// it comes, with a body of its own that sways by `sway` or without one.
    fn attacks_with_body(sway: Option<f64>, sec: u64) -> Vec<f64> {
        let mut shared = Arc::new(heard([]));
        let mut voice = TemporalParticipation::new(FS as u32, 1.0 / 1.3, 1.0, 0, 3, HOP);
        voice.set_body(
            sway.map(|sway| MovingBody {
                sway: sway as f32,
                gather: 0.0,
            }),
            3,
        );
        let mut out = vec![];
        for now in (0..sec * FS as u64).step_by(HOP as usize) {
            if now % 24_000 < HOP {
                Arc::get_mut(&mut shared)
                    .unwrap()
                    .observe(now - now % 24_000);
            }
            Arc::get_mut(&mut shared).unwrap().move_bodies(
                sway.map(|s| s as f32).into_iter(),
                now,
                HOP,
            );
            voice.listen_for_rhythm(Some(&HeardRhythm {
                shared: shared.clone(),
                weight: 1.0,
            }));
            while let Some(at) = voice.candidate(now, now + HOP, true, None, None) {
                voice.resolve(at, true);
                out.push(at as f64 / FS);
            }
            voice.rhythm.forget();
        }
        out
    }

    /// The turns after 12 s of the same Voice with a swaying body, and whether it
    /// would keep a moved pitch for a later turn at each, gathering by `depth`.
    fn holds_with_body(depth: f32, sec: u64) -> Vec<bool> {
        let mut shared = Arc::new(heard([]));
        let mut voice = TemporalParticipation::new(FS as u32, 1.0 / 1.3, 1.0, 0, 3, HOP);
        voice.set_body(
            Some(MovingBody {
                sway: 1.0,
                gather: depth,
            }),
            3,
        );
        let mut out = vec![];
        for now in (0..sec * FS as u64).step_by(HOP as usize) {
            if now % 24_000 < HOP {
                Arc::get_mut(&mut shared)
                    .unwrap()
                    .observe(now - now % 24_000);
            }
            Arc::get_mut(&mut shared)
                .unwrap()
                .move_bodies([1.0].into_iter(), now, HOP);
            voice.listen_for_rhythm(Some(&HeardRhythm {
                shared: shared.clone(),
                weight: 1.0,
            }));
            while let Some(at) = voice.candidate(now, now + HOP, true, None, None) {
                if at > 12 * FS as u64 {
                    out.push(voice.body_holds(at));
                }
                voice.resolve(at, true);
            }
            voice.rhythm.forget();
        }
        out
    }

    #[test]
    fn a_voice_keeps_a_moved_pitch_for_the_turn_at_which_its_whole_body_arrives() {
        // The Voice attacks with its leg on every second pulse, and its whole body
        // arrives with every second of those turns.
        let holds = holds_with_body(1.0, 60);
        assert!(holds.len() >= 40, "{holds:?}");
        let kept = |parity: usize| {
            let turns = holds.iter().skip(parity).step_by(2);
            turns.filter(|h| **h).count() as f64 / (holds.len() / 2) as f64
        };
        let (with, without) = if kept(0) < kept(1) {
            (kept(0), kept(1))
        } else {
            (kept(1), kept(0))
        };
        assert!(with == 0.0 && without > 0.5, "{with} {without} {holds:?}");
        // At depth zero every turn sounds a moved pitch.
        assert!(holds_with_body(0.0, 30).iter().all(|h| !h));
    }

    #[test]
    fn a_voice_with_a_body_takes_a_level_of_the_pulse_and_keeps_to_it() {
        // Without a body the Voice joins the pulse turn by turn: two pulses, then three.
        let own = attacks_with_body(None, 24);
        let gaps = |at: &[f64]| -> Vec<f64> {
            let late: Vec<f64> = at.iter().copied().filter(|t| *t > 12.0).collect();
            late.windows(2).map(|w| w[1] - w[0]).collect()
        };
        assert!(gaps(&own).iter().any(|g| (g - 1.5).abs() < 0.05), "{own:?}");
        // With one, the part nearest its pace takes two pulses and it attacks on every
        // second.
        for sway in [0.0, 1.0] {
            let with = attacks_with_body(Some(sway), 24);
            let gaps = gaps(&with);
            assert!(gaps.len() >= 10, "{sway}: {with:?}");
            assert!(
                gaps.iter().all(|g| (g - 1.0).abs() < 0.03),
                "{sway}: {with:?}"
            );
            assert!(
                with.iter()
                    .filter(|t| **t > 12.0)
                    .all(|t| off_beat(*t) < 0.03)
            );
        }
    }

    #[cfg(feature = "profile-alloc")]
    #[test]
    fn hearing_and_choosing_allocate_nothing() {
        let mut shared = Arc::new(heard((0..=16).map(|k| 0.5 * f64::from(k))));
        let start = shared.last().unwrap();
        let mut body = TemporalParticipation::new(FS as u32, 1.0 / 1.3, 1.0, start, 3, HOP);
        let mut chosen = 0;
        crate::runtime_profile::begin_allocations();
        for now in (start..start + 3 * FS as u64).step_by(HOP as usize) {
            body.listen_for_rhythm(Some(&HeardRhythm {
                shared: shared.clone(),
                weight: 1.0,
            }));
            while let Some(at) = body.candidate(now, now + HOP, true, None, None) {
                body.resolve(at, true);
                chosen += 1;
            }
            body.rhythm.forget();
            if now % 24_000 < HOP {
                Arc::get_mut(&mut shared).unwrap().observe(now);
            }
        }
        let a = crate::runtime_profile::finish_allocations().unwrap();
        assert!(chosen > 1);
        assert_eq!((a.count, a.bytes), (0, 0));
    }
}
