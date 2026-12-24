//! Shared Voice-agnostic temporal primitives used across Voice, Flora, Rain,
//! and shared opportunity sources (`HarmonicRhythm`).

pub(crate) mod beat_clock;
pub(crate) mod onset_response;
pub(crate) mod ramp;
pub(crate) mod span;
pub(crate) mod sway;

/// The habitat meter as heard from audio at one hop, shared by Flora, Rain,
/// Voices and the harmonic rhythm.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub(crate) struct MeterObservation {
    pub(crate) observed_end: Option<u64>,
    pub(crate) known: bool,
    /// Share of the loudness that is new, from 0 to 1.
    pub(crate) salience: f32,
    pub(crate) state: crate::core::meter::MeterState,
}
