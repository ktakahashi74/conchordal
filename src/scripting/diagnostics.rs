use super::{ScriptWarning, ScriptWarnings};
use rhai::{EvalAltResult, Position};
use std::collections::BTreeMap;
use std::fmt::Display;
#[cfg(feature = "native")]
use std::sync::Weak;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Credit {
    pub actions: usize,
    pub bytes: usize,
}

#[cfg(feature = "native")]
impl Credit {
    pub fn fits(self, available: Self) -> bool {
        self.actions <= available.actions && self.bytes <= available.bytes
    }
}

#[derive(Clone, Debug, Default)]
pub struct ScriptStatus {
    pub evaluated_through: f64,
    pub done: bool,
    pub error: Option<String>,
    pub error_position: Option<rhai::Position>,
    pub stopped: bool,
    pub warnings: Vec<ScriptWarning>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct WarningStore {
    pub(super) entries: BTreeMap<(&'static str, rhai::Position), ScriptWarning>,
    #[cfg(feature = "native")]
    pub(super) outbox: Option<Weak<super::score::ScoreStream>>,
}

impl WarningStore {
    pub fn push(&mut self, warning: ScriptWarning) {
        #[cfg(feature = "native")]
        if let Some(stream) = self.outbox.as_ref().and_then(Weak::upgrade) {
            stream.state.lock().unwrap().warn(warning);
            stream.changed.notify_all();
            return;
        }
        {
            self.entries
                .entry((warning.kind, warning.position))
                .and_modify(|entry| entry.count += 1)
                .or_insert(warning);
        }
    }
    pub fn snapshot(&self) -> Vec<ScriptWarning> {
        #[cfg(feature = "native")]
        if let Some(stream) = self.outbox.as_ref().and_then(Weak::upgrade) {
            return stream
                .state
                .lock()
                .unwrap()
                .warnings
                .values()
                .cloned()
                .collect();
        }
        self.entries.values().cloned().collect()
    }
    #[cfg(test)]
    pub fn iter(&self) -> impl Iterator<Item = &ScriptWarning> {
        self.entries.values()
    }
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Checks the numbers passed to one call of a script word. A number that is not
/// a finite f32 stops the script. A finite one that the word cannot use is
/// replaced, and the warning names the replacement.
pub(super) struct NumberCheck<'a> {
    pub word: &'static str,
    pub diagnostics: &'a ScriptWarnings,
    pub position: Position,
}

impl NumberCheck<'_> {
    pub fn finite(&self, value: f32) -> Result<f32, Box<EvalAltResult>> {
        if value.is_finite() {
            return Ok(value);
        }
        Err(Box::new(EvalAltResult::ErrorRuntime(
            format!("{}() expects a finite number; got {value}", self.word).into(),
            self.position,
        )))
    }

    pub fn within(&self, value: f32, min: f32, max: f32) -> Result<f32, Box<EvalAltResult>> {
        let value = self.finite(value)?;
        Ok(self.replace(value, value.clamp(min, max)))
    }

    /// For words that fall back to a default instead of a bound.
    pub fn positive_or(&self, value: f32, fallback: f32) -> Result<f32, Box<EvalAltResult>> {
        let value = self.finite(value)?;
        Ok(self.replace(value, if value > 0.0 { value } else { fallback }))
    }

    /// For the elements of a ratio list, which drops those at or below zero.
    pub fn positive_ratio(&self, ratio: f32) -> Result<(), Box<EvalAltResult>> {
        if self.finite(ratio)? <= 0.0 {
            self.warn(format!(
                "{}() ignored the ratio {ratio}; ratios are greater than zero",
                self.word
            ));
        }
        Ok(())
    }

    /// Check the argument of a one-number Population word.
    pub fn population(&self, value: f32) -> Result<f32, Box<EvalAltResult>> {
        use crate::scenario::control::{
            MAX_CONTINUOUS_DRIVE, MAX_FREQ_HZ, MAX_TIMBRE_MOTION_CENTS, MIN_FREQ_HZ,
        };
        let (min, max) = match self.word {
            // The setters of these weights warn and use 0 or saturate, as decided
            // when the words were adopted.
            "rest_on_habituation" | "syncopate" | "tail_roughness_aversion" => return Ok(value),
            "amp"
            | "brightness"
            | "spread"
            | "tie"
            | "tie_repeats"
            | "follow_rhythm"
            | "move_along"
            | "gather_moves"
            | "articulation_persistence"
            | "entrainment"
            | "listen_first"
            | "measure_accent"
            | "respawn_min_consonance" => (0.0, 1.0),
            "avoid_neighbors"
            | "move_cost"
            | "move_on"
            | "temperature"
            | "glide"
            | "reattack_above"
            | "rest"
            | "respawn_hereditary"
            | "respawn_background_death_rate"
            | "respawn_spacing" => (0.0, f32::MAX),
            "sustain_drive" => (0.0, MAX_CONTINUOUS_DRIVE),
            "freq" => (MIN_FREQ_HZ, MAX_FREQ_HZ),
            "microtiming" => (-0.5, 0.5),
            "sway" => (0.0, 4.0),
            "attack_noise" => (-80.0, 0.0),
            "motion" => (0.0, MAX_TIMBRE_MOTION_CENTS),
            // The setter reports a finite value that it ignores.
            _ => (f32::MIN, f32::MAX),
        };
        self.within(value, min, max)
    }

    pub fn replace<T: PartialEq + Display>(&self, value: T, used: T) -> T {
        if value != used {
            self.warn(format!("{}() got {value}; using {used}", self.word));
        }
        used
    }

    fn warn(&self, message: String) {
        self.diagnostics
            .lock()
            .expect("lock script warnings")
            .push(ScriptWarning {
                kind: "number_replaced",
                count: 1,
                message,
                position: self.position,
            });
    }
}
