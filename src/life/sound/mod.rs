pub mod any_backend;
pub mod attack_noise;
#[cfg(any(test, feature = "research"))]
pub(crate) mod bank_forecast;
pub mod control;
#[cfg(any(test, feature = "research"))]
pub(crate) mod control_forecast;
pub(crate) mod envelope;
pub mod events;
pub mod modal_engine;
pub(crate) mod mode_utils;
pub mod oscillator_bank;
pub mod pitch_motion;
pub mod render_modulator;
pub(crate) mod render_prototype;
#[cfg(any(test, feature = "research"))]
pub(crate) mod sine_forecast;
pub(crate) mod spectral;
pub mod tone;

pub use any_backend::AnyBackend;
pub use control::{ControlRamp, ToneControlBlock};
pub use events::{BodyKind, BodySnapshot, VoiceId};
pub use modal_engine::{ModalEngine, ModalMode, ModeShape};
pub(crate) use render_modulator::RenderModulator;
pub use render_modulator::RenderModulatorSpec;
pub use tone::{Tone, ToneAdsr, default_release_ticks};
