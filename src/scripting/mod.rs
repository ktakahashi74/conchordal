mod context;
mod diagnostics;
#[cfg(feature = "native")]
pub(crate) mod score;
pub use diagnostics::ScriptStatus;
pub mod defs_gen;
pub(crate) mod docs;
mod engine;
mod placement;
mod spec;

use context::ScriptWarnings;
use context::{
    ENDLESS_HINT, MAX_FINITE_OPERATIONS, PopulationStatus, RampPatch, RampResident,
    update_flora_numeric, update_rain_numeric,
};
pub use context::{ScriptContext, ScriptWarning};
use diagnostics::NumberCheck;
pub use placement::{Bus, BusSet, Placement};
use spec::{
    FloraHandle, FloraPitchChange, FloraSpecHandle, PitchChange, PopulationSpec, RainHandle,
    RainSpecHandle, RampCurve, TimingAxis, validate_flora_numeric,
};
pub use spec::{PopulationHandle, PopulationSpecHandle, Ramp};

use std::collections::BTreeMap;
#[cfg(feature = "native")]
use std::fs;
use std::sync::{Arc, Mutex};

#[cfg(feature = "native")]
use rand::random;
use rhai::{Array, Dynamic, Engine, EvalAltResult, FLOAT, FnPtr, INT, NativeCallContext, Position};

use crate::core::landscape::PitchObjectiveMode;
use crate::core::mode_pattern::{DEFAULT_MAX_MUL, DEFAULT_MIN_MUL, ModePattern};

use crate::core::meter::{MeterShaping, sane_basin};
use crate::scenario::PhonationTiming;
use crate::scenario::control::{
    BodyMethod, ControlUpdate, MAX_FREQ_HZ, MAX_TIMBRE_UNISON, MIN_CROWDING_SIGMA_CENTS,
    MIN_FREQ_HZ, MoveCostTimeScale, PhonationGate, PitchApplyMode, PitchCoreKind, PitchMode,
    Routing, VoiceControl,
};
use crate::scenario::lifecycle::LifecycleConfig;
use crate::scenario::{
    Action, ControlUpdateMode, CoupledTimingSpec, DurationSpec, EnvelopeConfig, FieldSampling,
    FieldTarget, FloraPatch, FloraSeeding, FloraSpec, FloraTone, PhonationSpec, RainPatch,
    RainSpec, RespawnPeakBiasConfig, RespawnPolicy, RhythmRelation, RhythmRole, ScaffoldConfig,
    Scenario, ScenarioEnd, SceneMarker, SpawnStrategy, TimedEvent, VoiceSpec,
};

fn parse_enum<T: Copy>(
    label: &str,
    name: &str,
    position: Position,
    values: &[(&str, T)],
) -> Result<T, Box<EvalAltResult>> {
    values
        .iter()
        .find(|(key, _)| *key == name)
        .map(|(_, value)| *value)
        .ok_or_else(|| {
            let expected = values
                .iter()
                .map(|(key, _)| *key)
                .collect::<Vec<_>>()
                .join(" or ");
            Box::new(EvalAltResult::ErrorRuntime(
                format!("{label} expects {expected}; got '{name}' (names are case-sensitive)")
                    .into(),
                position,
            ))
        })
}

const DEFAULT_GATE_COUNT: u32 = 5;
const DEFAULT_CONSONANCE_MOVEMENT_GLIDE_TAU_SEC: f32 = 0.30;

fn rhai_array_to_f32(
    values: Array,
    label: &str,
    diagnostics: &ScriptWarnings,
    position: Position,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(values.len());
    for value in values {
        if let Some(v) = value.clone().try_cast::<FLOAT>() {
            out.push(v as f32);
            continue;
        }
        if let Some(v) = value.try_cast::<INT>() {
            out.push(v as f32);
            continue;
        }
        diagnostics
            .lock()
            .expect("lock script warnings")
            .push(ScriptWarning {
                kind: "nonnumeric_array_element",
                count: 1,
                message: format!("{label} expects numeric array elements"),
                position,
            });
    }
    out
}

pub struct ScriptHost;

#[derive(Debug, Clone)]
pub struct ScriptError {
    pub message: String,
    pub path: Option<String>,
    pub position: Option<Position>,
}

impl ScriptError {
    pub fn new(message: impl Into<String>, position: Option<Position>) -> Self {
        Self {
            message: message.into(),
            path: None,
            position,
        }
    }

    pub(crate) fn at_path(mut self, path: Option<&str>) -> Self {
        self.path = path.map(Into::into);
        self
    }

    /// Point at the statement that failed. Rhai keeps the outer calls in its message.
    pub fn from_eval(mut err: Box<EvalAltResult>, path: Option<&str>) -> Self {
        fn innermost(err: &mut EvalAltResult) -> (Position, Option<String>) {
            let (inner, reason) = match err {
                EvalAltResult::ErrorInFunctionCall(_, _, inner, _)
                | EvalAltResult::ErrorInModule(_, inner, _) => innermost(inner),
                // Rhai displays "Script terminated" and leaves the reason out.
                EvalAltResult::ErrorTerminated(reason, _) => {
                    (Position::NONE, Some(reason.to_string()))
                }
                _ => (Position::NONE, None),
            };
            if inner.is_none() {
                (err.take_position(), reason)
            } else {
                (inner, reason)
            }
        }
        let (position, reason) = innermost(&mut err);
        ScriptError::new(
            reason.unwrap_or_else(|| err.to_string()),
            (!position.is_none()).then_some(position),
        )
        .at_path(path)
    }
}

/// `path:line:col: message`, without the parts that are unknown.
pub(crate) fn locate(
    path: Option<&str>,
    line: Option<usize>,
    column: Option<usize>,
    message: &str,
) -> String {
    let mut at = path.map_or_else(String::new, |path| format!("{path}:"));
    for number in [line, line.and(column)].into_iter().flatten() {
        at.push_str(&format!("{number}:"));
    }
    if !at.is_empty() {
        at.push(' ');
    }
    at + message
}

impl std::fmt::Display for ScriptError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&locate(
            self.path.as_deref(),
            self.position.and_then(|p| p.line()),
            self.position.and_then(|p| p.position()),
            &self.message,
        ))
    }
}

impl std::error::Error for ScriptError {}

#[cfg(test)]
mod score_tests;
#[cfg(test)]
mod tests;
