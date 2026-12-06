use super::*;

pub(super) struct SequenceHop;

impl SequenceHop {
    #[inline(always)]
    pub(super) fn begin(_: &mut Voice, _: Tick) -> Self {
        Self
    }

    #[inline(always)]
    pub(super) fn active(&self) -> bool {
        false
    }

    #[inline(always)]
    pub(super) fn step_count(&self, native: usize) -> usize {
        native
    }

    #[inline(always)]
    pub(super) fn step(
        &self,
        _: &CoreTickCtx,
        _: usize,
        native: impl FnOnce() -> (Tick, f32, f32),
    ) -> Option<(Tick, f32, f32)> {
        Some(native())
    }

    #[inline(always)]
    pub(super) fn consume_until(
        &mut self,
        _: &mut Voice,
        _: &PhonationBatch,
        _: Tick,
        _: Option<f32>,
    ) {
    }

    #[inline(always)]
    pub(super) fn decide(&self, _: &mut Voice, _: usize, _: SequenceField<'_>) {}

    #[inline(always)]
    pub(super) fn finish_decisions(&mut self, _: &mut Voice, _: &PhonationBatch, _: Tick) {}

    #[inline(always)]
    pub(super) fn restore(self, _: &mut Voice, _: &PhonationBatch, _: Tick) {}
}
