#[cfg(feature = "research")]
use crate::temporal_cognition::harmonic_relations::consumer::Use;

#[cfg(feature = "research")]
#[derive(Clone, Copy, Default)]
pub(super) struct RelationChoice<'a> {
    pub(super) temporal: Option<&'a Use>,
    pub(super) current: Option<f32>,
}

#[cfg(not(feature = "research"))]
#[derive(Clone, Copy, Default)]
pub(super) struct RelationChoice<'a>(std::marker::PhantomData<&'a ()>);

#[cfg(feature = "research")]
impl RelationChoice<'_> {
    pub(super) fn choose_spawn_candidate(
        &self,
        frequencies: &[f32],
        baseline: usize,
        mut score: impl FnMut(usize) -> f64,
    ) -> usize {
        let Some(active) = self.temporal.filter(|u| u.active()) else {
            return baseline;
        };
        let last = frequencies.len() - 1;
        // Respawn's max_by keeps the last candidate on a tie.
        last - active.choose_scored(frequencies.len(), last - baseline, |i| {
            (
                Some(frequencies[last - i].log2()),
                None,
                score(last - i),
                false,
            )
        })
    }
}

#[cfg(not(feature = "research"))]
impl RelationChoice<'_> {
    #[inline(always)]
    pub(super) fn choose_spawn_candidate(
        &self,
        _: &[f32],
        baseline: usize,
        _: impl FnMut(usize) -> f64,
    ) -> usize {
        baseline
    }
}
