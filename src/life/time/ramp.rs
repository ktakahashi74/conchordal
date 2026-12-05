//! Sample-rate linear gain ramp shared by placed sources.

/// Reaches `target` exactly after `ceil(seconds * fs)` samples, the bound the room
/// reservation assumes for non-Voice fades. Each value is the closed form
/// `target - step * left`, so long ramps do not accumulate rounding.
#[derive(Clone, Debug)]
pub(crate) struct LinearRamp {
    pub(crate) value: f32,
    target: f32,
    step: f32,
    /// Samples until the target is reached.
    pub(crate) left: usize,
}

impl LinearRamp {
    pub(crate) fn new(value: f32) -> Self {
        Self {
            value,
            target: value,
            step: 0.0,
            left: 0,
        }
    }

    pub(crate) fn to(&mut self, target: f32, seconds: f32, fs: f32) {
        self.target = target;
        self.left = (seconds.max(0.0) * fs).ceil() as usize;
        if self.left == 0 {
            self.value = target;
            self.step = 0.0;
        } else {
            self.step = (target - self.value) / self.left as f32;
        }
    }

    pub(crate) fn tick(&mut self) -> f32 {
        if self.left > 0 {
            self.left -= 1;
            self.value = if self.left == 0 {
                self.target
            } else {
                self.target - self.step * self.left as f32
            };
        }
        self.value
    }
}

#[cfg(test)]
mod tests {
    use super::LinearRamp;

    #[test]
    fn nonpositive_and_nan_durations_jump_to_the_target() {
        for seconds in [0.0, -1.0, f32::NAN] {
            let mut ramp = LinearRamp::new(0.25);
            ramp.to(1.0, seconds, 48_000.0);
            assert_eq!((ramp.value, ramp.left), (1.0, 0));
            assert_eq!(ramp.tick(), 1.0);
        }
    }

    #[test]
    fn any_positive_duration_takes_at_least_one_sample() {
        let fs = 48_000.0;
        let mut ramp = LinearRamp::new(1.0);
        ramp.to(0.0, 0.4 / fs, fs);
        assert_eq!(ramp.left, 1);
        assert_eq!(ramp.value, 1.0);
        assert_eq!(ramp.tick(), 0.0);
        assert_eq!(ramp.left, 0);
    }

    #[test]
    fn long_ramps_follow_the_closed_form_and_end_exactly() {
        let fs = 48_000.0;
        let mut ramp = LinearRamp::new(0.0);
        ramp.to(1.0, 2.0, fs);
        let total = ramp.left;
        assert_eq!(total, 96_000);
        let step = 1.0 / total as f32;
        for t in 1..=total {
            let value = ramp.tick();
            let left = total - t;
            let expected = if left == 0 {
                1.0
            } else {
                1.0 - step * left as f32
            };
            assert_eq!(value.to_bits(), expected.to_bits(), "sample {t}");
            if t % 24_000 == 0 {
                assert_eq!(value, t as f32 / total as f32);
            }
        }
        assert_eq!(ramp.tick(), 1.0);
    }

    /// `room_reservation::release_end` keeps a non-Voice slot for `ceil(fade * fs)` samples.
    #[test]
    fn fade_length_matches_the_room_reservation_bound() {
        for fs in [44_100.0_f32, 48_000.0] {
            for fade in [0.0001_f32, 0.01, 0.37, 1.0, 2.5, 6.0, 30.0] {
                let mut ramp = LinearRamp::new(1.0);
                ramp.to(0.0, fade, fs);
                let total = ramp.left;
                assert_eq!(total as f64, f64::from((fade * fs).ceil()));
                let mut samples = 1;
                while ramp.tick() != 0.0 {
                    samples += 1;
                }
                assert_eq!(samples, total);
            }
        }
    }
}
