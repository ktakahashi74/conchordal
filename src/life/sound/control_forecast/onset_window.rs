use super::*;

impl ControlForecast {
    /// Includes the target sample's control step, without stepping a DSP backend.
    /// Ticks where the amplitude target steps.
    pub(crate) fn steps(self) -> [Option<u64>; 4] {
        let mut out = [None; 4];
        if let Some(updates) = self.amplitude_updates {
            for (slot, update) in out.iter_mut().zip(&updates.events[..updates.len]) {
                *slot = Some(update.at_sample.max(self.issued_at));
            }
        }
        out
    }

    /// Span bound while `[from, to)` overlaps an amplitude-smoothing transient: the same
    /// `2 lambda h <= 0.1` rule as the envelope decay, over seven time constants after the
    /// issue or a target step.
    pub(crate) fn smoothing_span(self, [from, to]: [u64; 2]) -> Option<u64> {
        let alpha = f64::from(self.amplitude_smoothing?.alpha);
        if !(alpha > 0. && alpha < 1.) {
            return None;
        }
        let lambda = -(1. - alpha).ln();
        let settle = (7. / lambda).ceil() as u64;
        std::iter::once(Some(self.issued_at))
            .chain(self.steps())
            .flatten()
            .any(|at| from < at.saturating_add(settle) && to > at)
            .then_some((0.1 / (2. * lambda)) as u64)
    }
}
