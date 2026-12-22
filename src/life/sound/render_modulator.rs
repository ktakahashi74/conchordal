use crate::core::meter::MeterAdvance;
use crate::core::meter::MeterState;
use crate::life::voice::ArticulationSignal;

#[derive(Clone, Debug)]
#[cfg_attr(test, derive(serde::Serialize, serde::Deserialize))]
pub enum RenderModulatorSpec {
    Unmodulated,
    /// Author rule: a slow LFO with a shared beat-confidence boost. `subdivision.confidence`
    /// in the rhythm view given to Voices and tones holds the beat confidence
    /// (`drive_habitat_meter`).
    DroneSway {
        phase: f32,
        sway_rate: f32,
    },
}

#[derive(Clone, Debug)]
pub(crate) enum RenderModulator {
    Unmodulated,
    DroneSway { phase: f32, sway_rate: f32 },
}

impl RenderModulator {
    pub(crate) fn from_spec(spec: RenderModulatorSpec) -> Self {
        match spec {
            RenderModulatorSpec::Unmodulated => Self::Unmodulated,
            RenderModulatorSpec::DroneSway { phase, sway_rate } => Self::DroneSway {
                phase,
                sway_rate: sway_rate.max(0.01),
            },
        }
    }

    pub(crate) fn spec(&self) -> RenderModulatorSpec {
        match *self {
            Self::Unmodulated => RenderModulatorSpec::Unmodulated,
            Self::DroneSway { phase, sway_rate } => {
                RenderModulatorSpec::DroneSway { phase, sway_rate }
            }
        }
    }

    #[cfg(any(test, feature = "research"))]
    pub(crate) fn amplitude_model(
        &self,
        rhythms: &MeterState,
    ) -> super::control_forecast::AmplitudeModel {
        use super::control_forecast::AmplitudeModel;
        match *self {
            Self::Unmodulated => AmplitudeModel::Unmodulated { gain: 1.0 },
            Self::DroneSway { phase, sway_rate } => AmplitudeModel::DroneSway {
                phase,
                sway_rate,
                alpha: rhythms.subdivision.confidence,
            },
        }
    }

    pub(crate) fn process(&mut self, rhythms: &MeterState, dt: f32) -> ArticulationSignal {
        let Self::DroneSway { phase, sway_rate } = self else {
            return ArticulationSignal {
                amplitude: 1.0,
                strike_gain: 1.0,
                is_active: true,
                relaxation: 0.0,
                tension: 0.0,
            };
        };
        let omega = std::f32::consts::TAU * sway_rate.max(0.01);
        *phase = (*phase + omega * dt.max(0.0)).rem_euclid(std::f32::consts::TAU);
        let lfo = 0.5 * (phase.sin() + 1.0);
        let relax_boost = 1.0 + rhythms.subdivision.confidence * 0.5;
        let amplitude = ((0.3 + 0.7 * lfo) * relax_boost).clamp(0.0, 1.0);
        ArticulationSignal {
            amplitude,
            strike_gain: amplitude,
            is_active: true,
            relaxation: rhythms.subdivision.confidence,
            tension: rhythms.subdivision_prediction_error() * 0.25,
        }
    }
}
