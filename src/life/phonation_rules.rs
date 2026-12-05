use super::*;

pub enum OnsetRule {
    None,
    /// Fire on every live candidate, each onset carrying `strength` (1.0 = plain
    /// beat, > 1.0 = accent).
    Always {
        strength: f32,
    },
    #[cfg(test)]
    Custom(Box<dyn FnMut(&IntervalInput, &CoreState) -> Option<OnsetKick> + Send>),
}

impl OnsetRule {
    /// Renewal inter-onset interval used by the coupling clock to shape the
    /// free-running (low-coupling) limit: a regular period when `depth == 0` and
    /// a clustered, gappy non-metric texture as `depth` rises.
    pub(crate) fn flow_next_ioi(
        mean_rate_hz: f32,
        depth: f32,
        cluster_remaining: &mut u8,
        rng: &mut SmallRng,
    ) -> f32 {
        crate::life::time::beat_clock::flow_next_ioi(mean_rate_hz, depth, cluster_remaining, rng)
    }

    pub fn on_candidate(&mut self, c: &IntervalInput, state: &CoreState) -> Option<OnsetKick> {
        match self {
            OnsetRule::None => None,
            OnsetRule::Always { strength } => {
                if !state.is_alive || c.weight <= 0.0 {
                    return None;
                }
                Some(OnsetKick {
                    strength: *strength,
                })
            }
            #[cfg(test)]
            OnsetRule::Custom(f) => f(c, state),
        }
    }

    pub(super) fn from_config(config: &OnsetConfig) -> Self {
        match config {
            OnsetConfig::None => OnsetRule::None,
            OnsetConfig::Always { strength } => OnsetRule::Always {
                strength: *strength,
            },
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct OnsetContext {
    pub tone_id: ToneId,
    pub tick: Tick,
    pub gate: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DurationPlan {
    None,
    HoldTheta(f32),
}

pub enum DurationRule {
    FixedGate {
        length_gates: u32,
    },
    #[cfg(test)]
    Custom(Box<dyn FnMut(OnsetContext) -> DurationPlan + Send>),
}

impl DurationRule {
    pub fn fixed_gate(length_gates: u32) -> Self {
        DurationRule::FixedGate { length_gates }
    }

    pub fn on_note_on(&mut self, _onset: OnsetContext) -> DurationPlan {
        #[cfg(test)]
        if let DurationRule::Custom(f) = self {
            return f(_onset);
        }
        DurationPlan::HoldTheta(self.estimate_hold().unwrap())
    }

    pub(super) fn estimate_hold(&self) -> Option<f32> {
        match self {
            DurationRule::FixedGate { length_gates } => Some(*length_gates as f32),
            #[cfg(test)]
            DurationRule::Custom(_) => None,
        }
    }

    pub(super) fn from_config(config: &DurationConfig) -> Self {
        match config {
            DurationConfig::FixedGate { length_gates } => DurationRule::fixed_gate(*length_gates),
        }
    }
}
