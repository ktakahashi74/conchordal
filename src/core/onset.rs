//! Onset evidence shared by temporal observers.

pub(crate) const REFRACTORY_SEC: f32 = 0.06;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Onset {
    pub(crate) fired: bool,
    /// Where in the hop it began, from 0 to 1. Negative if it began before the hop.
    pub(crate) frac: f32,
}

/// What one hop brought to a meter.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Heard {
    /// Share of the loudness that is new, from 0 to 1. At an onset, its strength.
    pub(crate) salience: f32,
    pub(crate) onset: Onset,
}

/// Reads onsets from the drive curves that meter tests write by hand.
#[cfg(test)]
#[derive(Clone, Debug, Default)]
pub(crate) struct OnsetDetector {
    baseline: f32,
    variance: f32,
    refractory_left: f32,
    previous_drive: f32,
}

#[cfg(test)]
impl OnsetDetector {
    pub(crate) fn hear(&mut self, dt: f32, drive: Option<f32>) -> Option<Heard> {
        let Some(drive) = drive else {
            self.advance_missing(dt);
            return None;
        };
        let salience = drive.clamp(0.0, 1.0);
        Some(Heard {
            salience,
            onset: self.process(dt, salience),
        })
    }

    pub(crate) fn advance_missing(&mut self, dt: f32) {
        self.refractory_left = (self.refractory_left - dt).max(0.0);
    }

    pub(crate) fn process(&mut self, dt: f32, drive: f32) -> Onset {
        let a = (-dt / 1.0).exp();
        self.baseline = a * self.baseline + (1.0 - a) * drive;
        let dev = drive - self.baseline;
        self.variance = a * self.variance + (1.0 - a) * dev * dev;
        let std = self.variance.max(1e-6).sqrt();
        let threshold = (self.baseline + 2.0 * std).clamp(0.01, 0.95);
        self.refractory_left = (self.refractory_left - dt).max(0.0);
        let mut onset = Onset::default();
        if self.refractory_left <= 0.0 && self.previous_drive < threshold && drive >= threshold {
            let denominator = (drive - self.previous_drive).max(1e-6);
            onset.frac = ((threshold - self.previous_drive) / denominator).clamp(0.0, 1.0);
            onset.fired = true;
            self.refractory_left = REFRACTORY_SEC;
        }
        self.previous_drive = drive;
        onset
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_fast_time_does_not_update_baseline_variance_or_previous_drive() {
        let mut detector = OnsetDetector::default();
        detector.process(0.01, 1.0);
        let before = detector.clone();
        detector.advance_missing(0.01);
        assert_eq!(detector.baseline.to_bits(), before.baseline.to_bits());
        assert_eq!(detector.variance.to_bits(), before.variance.to_bits());
        assert_eq!(
            detector.previous_drive.to_bits(),
            before.previous_drive.to_bits()
        );
        assert_eq!(
            detector.refractory_left,
            (before.refractory_left - 0.01).max(0.0)
        );
    }
}
