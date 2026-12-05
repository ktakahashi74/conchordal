//! Bounded analytic control-amplitude forecasts from issued renderer state.

#[cfg(any(test, feature = "research"))]
#[path = "control_forecast/onset_window.rs"]
mod onset_window;

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub enum AmplitudeModel {
    Unmodulated {
        gain: f32,
    },
    DroneSway {
        phase: f32,
        sway_rate: f32,
        alpha: f32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct AmplitudeSmoothing {
    pub current: f32,
    pub target: f32,
    pub alpha: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct AmplitudeUpdate {
    pub at_sample: u64,
    pub target: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct AmplitudeUpdates {
    pub events: [AmplitudeUpdate; 4],
    pub len: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct ControlForecast {
    pub issued_at: u64,
    /// Exclusive absolute sample of the first unsupported or overflowing update.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_until: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub amplitude_smoothing: Option<AmplitudeSmoothing>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub amplitude_updates: Option<AmplitudeUpdates>,
    pub sample_dt: f32,
    pub starts_at: Option<u64>,
    pub model: AmplitudeModel,
}

impl ControlForecast {
    /// Closed-form renderer smoothing, including the target sample's update.
    pub(crate) fn amplitude_at(self, tick: u64, constant: f32) -> Option<f64> {
        if tick < self.issued_at || self.valid_until.is_some_and(|end| tick >= end) {
            return None;
        }
        let Some(s) = self.amplitude_smoothing else {
            return (constant.is_finite() && constant >= 0.).then_some(f64::from(constant));
        };
        if !s.current.is_finite()
            || !s.target.is_finite()
            || s.current < 0.
            || s.target < 0.
            || !(0. ..=1.).contains(&s.alpha)
        {
            return None;
        }
        let mut current = f64::from(s.current);
        let mut target = f64::from(s.target);
        let mut from = self.issued_at;
        if let Some(updates) = self.amplitude_updates {
            for update in &updates.events[..updates.len] {
                let at = update.at_sample.max(self.issued_at);
                if at > tick {
                    break;
                }
                let decay = (1. - f64::from(s.alpha)).powf((at - from) as f64);
                current = target + (current - target) * decay;
                target = f64::from(update.target);
                from = at;
            }
        }
        let steps = (tick - from).saturating_add(1) as f64;
        let decay = (1. - f64::from(s.alpha)).powf(steps);
        Some(target + (current - target) * decay)
    }

    #[cfg(test)]
    pub(crate) fn known_on(self, [start, end]: [u64; 2]) -> bool {
        start >= end
            || [start, end - 1]
                .into_iter()
                .all(|at| self.gain_at(at).is_some() && self.amplitude_at(at, 0.).is_some())
    }

    pub(crate) fn gain_at(self, tick: u64) -> Option<f64> {
        if tick < self.issued_at
            || self.valid_until.is_some_and(|end| tick >= end)
            || !self.sample_dt.is_finite()
            || self.sample_dt <= 0.
        {
            return None;
        }
        if self.starts_at.is_none_or(|start| tick < start) {
            return Some(0.);
        }
        let steps = (tick - self.issued_at).saturating_add(1) as f64;
        let gain = match self.model {
            AmplitudeModel::Unmodulated { gain } => f64::from(gain),
            AmplitudeModel::DroneSway {
                phase,
                sway_rate,
                alpha,
            } => {
                if !phase.is_finite() || !sway_rate.is_finite() || !alpha.is_finite() {
                    return None;
                }
                let step = f64::from(std::f32::consts::TAU * sway_rate.max(0.01) * self.sample_dt);
                let phase =
                    (f64::from(phase) + step * steps).rem_euclid(f64::from(std::f32::consts::TAU));
                ((0.3 + 0.7 * (0.5 * (phase.sin() + 1.))) * (1. + 0.5 * f64::from(alpha)))
                    .clamp(0., 1.)
            }
        };
        (gain.is_finite() && gain >= 0.).then_some(gain)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::meter::MeterState;
    use crate::life::sound::{RenderModulator, RenderModulatorSpec};

    #[test]
    fn amplitude_smoothing_matches_sample_steps_and_preserves_absolute_clock() {
        let mut maximum_error = 0_f64;
        for rate in [8000., 48000.] {
            for tau in [0., 0.001, 0.05, 1.] {
                let alpha = if tau == 0. {
                    1.
                } else {
                    1. - (-1_f32 / (rate * tau)).exp()
                };
                for (current, target) in [
                    (0_f32, 0.2_f32),
                    (0.5, 0.),
                    (0.1, 0.4),
                    (0.4, 0.1),
                    (0.1, 0.1),
                ] {
                    let frozen = ControlForecast {
                        issued_at: 100,
                        valid_until: Some(100 + 4 * rate as u64),
                        amplitude_smoothing: Some(AmplitudeSmoothing {
                            current,
                            target,
                            alpha,
                        }),
                        amplitude_updates: None,
                        sample_dt: 1. / rate,
                        starts_at: Some(100),
                        model: AmplitudeModel::Unmodulated { gain: 1. },
                    };
                    let mut actual = current;
                    for step in 0..4 * rate as u64 {
                        actual += alpha * (target - actual);
                        if step < 2 || step % 512 == 0 {
                            let predicted = frozen.amplitude_at(100 + step, 99.).unwrap();
                            let error = (predicted - f64::from(actual)).abs();
                            maximum_error = maximum_error.max(error);
                            // f32 accumulation can stop short of the target; no exactness claim.
                            assert!(
                                error < 0.001,
                                "rate={rate}, tau={tau}, {current}->{target}, step={step}, error={error}"
                            );
                        }
                    }
                    assert!(frozen.known_on([100, 100 + 4 * rate as u64]));
                    assert_eq!(frozen.amplitude_at(99, current), None);
                    assert_eq!(frozen.amplitude_at(100 + 4 * rate as u64, current), None);
                    let mut invalid = frozen;
                    invalid.amplitude_smoothing.as_mut().unwrap().alpha = f32::NAN;
                    assert_eq!(invalid.amplitude_at(100, current), None);
                    assert!(!invalid.known_on([100, 101]));
                }
            }
        }
        eprintln!("amplitude smoothing max absolute error={maximum_error}");
    }

    #[test]
    fn pending_update_is_an_exclusive_absolute_support_boundary() {
        let mut control = ControlForecast {
            issued_at: 100,
            valid_until: Some(800),
            amplitude_smoothing: None,
            amplitude_updates: None,
            sample_dt: 1. / 8000.,
            starts_at: Some(200),
            model: AmplitudeModel::Unmodulated { gain: 1. },
        };
        assert_eq!(control.gain_at(99), None);
        assert_eq!(control.gain_at(199), Some(0.));
        assert_eq!(control.gain_at(200), Some(1.));
        assert_eq!(control.gain_at(799), Some(1.));
        assert_eq!(control.gain_at(800), None);
        assert_eq!(control.gain_at(801), None);
        assert!(control.known_on([100, 800]));
        assert!(control.known_on([800, 800]));
        assert!(!control.known_on([100, 801]));
        assert!(!control.known_on([800, 801]));
        control.starts_at = None;
        assert_eq!(control.gain_at(799), Some(0.));
        assert_eq!(control.gain_at(800), None);
        control.valid_until = Some(100);
        assert_eq!(control.gain_at(100), None);
        assert!(!control.known_on([100, 101]));
    }

    #[test]
    fn issued_sway_matches_sample_stepped_modulation() {
        let rhythms = MeterState::default();
        for fs in [8_000., 48_000.] {
            let dt = 1. / fs;
            let spec = RenderModulatorSpec::DroneSway {
                phase: 0.3,
                sway_rate: 0.05,
            };
            let mut live = RenderModulator::from_spec(spec);
            for _ in 0..317 {
                live.process(&rhythms, dt);
            }
            let issued = ControlForecast {
                issued_at: 317,
                valid_until: None,
                amplitude_smoothing: None,
                amplitude_updates: None,
                sample_dt: dt,
                starts_at: Some(317),
                model: live.amplitude_model(&rhythms),
            };
            for tick in 317..900 {
                let reference = live.process(&rhythms, dt).amplitude as f64;
                assert!((issued.gain_at(tick).unwrap() - reference).abs() < 1e-4);
            }
        }
    }
}
