pub(crate) mod action_candidates;
pub(crate) mod adaptation;
pub(crate) mod arrival_cost;
pub mod community;
pub(crate) mod conductor;
mod control_adapters;
#[cfg(any(test, feature = "research"))]
pub(crate) mod energy_window;
pub(crate) mod flora;
pub mod gate_clock;
pub mod generator_model;
pub(crate) mod intonation;
pub(crate) mod metabolism_policy;
pub(crate) mod modal;
#[cfg(any(test, feature = "research"))]
pub(crate) mod onset_footprint;
pub(crate) mod owner;
pub mod phonation_engine;
pub(crate) mod placed;
pub(crate) mod rain;
pub(crate) mod report;
pub(crate) mod rhythm_follower;
pub mod schedule_renderer;
pub(crate) mod shape_policy;
#[cfg(feature = "research")]
pub(crate) mod support_action;
pub(crate) mod telemetry;
pub(crate) mod temporal_participation;
pub(crate) mod time;
#[cfg(any(test, feature = "research"))]
pub(crate) mod tone_energy;
pub mod voice;

#[cfg(any(test, feature = "research"))]
pub(crate) mod body_fitness;
pub(crate) mod body_metabolism;
pub mod sound;
#[cfg(test)]
mod tests;

#[cfg(feature = "research")]
pub(crate) mod melodic_continuity;
#[cfg(feature = "research")]
pub(crate) mod own_sequence;
#[cfg(feature = "research")]
pub(crate) mod phrase_boundary;
#[cfg(feature = "research")]
pub(crate) mod ppm_decay;
pub(crate) use time::span as span_gap;

pub(crate) mod harmonic_rhythm;
mod relation_choice;
