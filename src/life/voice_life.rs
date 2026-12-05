//! Per-Voice metabolism, energy economy, vitality, and viability gate.

use crate::core::float::sanitize01;
use crate::life::metabolism_policy::MetabolismPolicy;
use crate::scenario::LifecycleConfig;

#[inline]
pub(crate) fn normalized_vitality(energy: f32, vitality_exponent: f32) -> f32 {
    if !energy.is_finite() {
        return 0.0;
    }
    let mut vitality = energy.clamp(0.0, 1.0);
    let exponent = if vitality_exponent.is_finite() && vitality_exponent > 0.0 {
        vitality_exponent
    } else {
        1.0
    };
    vitality = vitality.powf(exponent);
    if vitality.is_finite() { vitality } else { 0.0 }
}

#[derive(Debug, Clone)]
pub(crate) struct VoiceLife {
    pub(crate) metabolism: Option<MetabolismPolicy>,
    pub(crate) energy: f32,
    pub(crate) endurance_sec: Option<f32>,
    #[cfg(test)]
    pub(crate) recovery_sec: Option<f32>,
    pub(crate) vitality_exponent: f32,
    pub(crate) vitality_level: f32,
    /// Whether vitality scales the note amplitude.
    pub(crate) vitality_scales_amp: bool,
    /// Whether zero energy triggers a community release fade.
    pub(crate) depletion_fade: bool,
    /// Whether phonation onsets apply `attack_delta` to energy.
    pub(crate) onset_costs_energy: bool,
    /// Whether continuous recharge evaluates the environment score instead of
    /// raw consonance.
    pub(crate) selection_environment: bool,
}

impl VoiceLife {
    pub(crate) fn from_config(config: &LifecycleConfig) -> Self {
        let onset_costs_energy =
            config.attack_cost_fraction.is_some() || config.attack_recharge_fraction.is_some();
        let active = onset_costs_energy
            || config.endurance_sec.is_some()
            || config.continuous_recharge_score_low.is_some();
        Self {
            metabolism: active.then(|| MetabolismPolicy::from_lifecycle(config)),
            energy: 1.0,
            endurance_sec: config.endurance_sec,
            #[cfg(test)]
            recovery_sec: config.recovery_sec,
            vitality_exponent: 0.5,
            vitality_level: 1.0,
            vitality_scales_amp: onset_costs_energy,
            depletion_fade: active,
            onset_costs_energy,
            selection_environment: config.selection_environment,
        }
    }

    /// Integrate basal drain and continuous recharge until energy is spent.
    pub(crate) fn step_continuous(&mut self, dt: f32, consonance_level: f32, selection_score: f32) {
        let Some(policy) = self.metabolism else {
            return;
        };
        if self.energy > 0.0 {
            let delta = policy.basal_delta(dt, consonance_level)
                + policy.continuous_recharge_delta(dt, consonance_level, selection_score);
            self.energy = (self.energy + delta).clamp(0.0, 1.0);
        }
    }

    /// Apply an explicit energy delta (clamped above at 1.0, below at 0.0).
    /// Returns `true` if energy is now depleted (`<= 0.0`).
    #[inline]
    pub(crate) fn apply_energy_delta(&mut self, delta: f32) -> bool {
        self.energy = (self.energy + delta).min(1.0);
        if !self.energy.is_finite() || self.energy <= 0.0 {
            self.energy = 0.0;
            true
        } else {
            false
        }
    }

    /// Apply per-onset attack cost and recharge. Returns `true` if energy became depleted.
    pub(crate) fn apply_onset(&mut self, consonance: f32, strength: f32) -> bool {
        if !self.onset_costs_energy || self.energy <= 0.0 {
            return false;
        }
        let strength = strength.clamp(0.0, 1.0);
        if strength <= 0.0 {
            return false;
        }
        let Some(policy) = self.metabolism else {
            return false;
        };
        let delta = policy.attack_delta(consonance);
        self.apply_energy_delta(delta * strength)
    }

    /// Hold pre-depletion vitality during the release fade.
    #[inline]
    pub(crate) fn sync_vitality(&mut self) -> f32 {
        if !self.vitality_scales_amp {
            return 1.0;
        }
        let computed = normalized_vitality(self.energy, self.vitality_exponent);
        if !self.energy.is_finite() {
            self.vitality_level = 0.0;
            return 0.0;
        }
        if self.energy > 0.0 {
            self.vitality_level = computed;
        }
        self.vitality_level
    }

    #[inline]
    pub(crate) fn vitality_scalar(&self) -> f32 {
        if self.vitality_scales_amp {
            sanitize01(self.vitality_level)
        } else {
            1.0
        }
    }

    /// Low bound of the consonance-viability window (`consonance_viability(low, _)`).
    #[inline]
    pub(crate) fn consonance_viability_low(&self) -> f32 {
        self.metabolism
            .and_then(|m| m.continuous_recharge_score_low)
            .unwrap_or(0.0)
    }

    /// True once a fade-depleting voice (formerly mortal drone) has spent its energy.
    #[inline]
    pub(crate) fn fade_depleted(&self) -> bool {
        self.depletion_fade && self.metabolism.is_some() && self.energy <= 0.0
    }

    #[inline]
    pub(crate) fn energy_depleted(&self) -> bool {
        self.metabolism.is_some() && self.energy <= 0.0
    }

    /// Parent energy reported to community respawn selection.
    #[inline]
    pub(crate) fn parent_energy(&self) -> f32 {
        if self.metabolism.is_some() {
            self.energy.max(0.0)
        } else {
            0.0
        }
    }

    /// Optional energy readout for body-metabolism assays.
    #[cfg(all(test, feature = "research"))]
    #[inline]
    pub(crate) fn assay_energy(&self) -> Option<f32> {
        self.metabolism.as_ref().map(|_| self.energy)
    }
}
