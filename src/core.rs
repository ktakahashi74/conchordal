pub(crate) mod analysis_worker;
pub(crate) mod attack_listener;
pub(crate) mod attack_rhythm;
pub(crate) mod auditory_frontend;
pub(crate) mod body_meter;
#[cfg(test)]
pub(crate) use auditory_frontend as auditory_shadow;
pub(crate) mod compensated;
pub mod consonance_kernel;
pub(crate) mod db;
pub(crate) mod density;
pub(crate) mod erb;
pub(crate) mod float;
pub(crate) mod habituation;
pub(crate) mod harmonic_ratios;
pub(crate) mod harmonic_support;
pub(crate) mod harmonicity_kernel;
pub(crate) mod history_prediction;
pub mod landscape;
pub mod log2space;
pub(crate) mod meter;
pub use meter::{MeterAdvance, MeterBand, MeterState};
pub mod mode_pattern;
pub(crate) mod onset;
pub(crate) mod onset_habituation;
pub(crate) mod peak_extraction;
pub(crate) mod phase;
pub mod psycho_state;
pub mod room;
pub(crate) mod roughness_kernel;
pub(crate) mod spectral_history;
pub(crate) mod stream;
pub(crate) mod temporal_expectation;
pub(crate) mod temporal_history;
pub mod timebase;
pub(crate) mod utils;

/// Runs `$body` once for each SIMD level this machine supports, binding the level's
/// name and token. Bodies wrap kernel calls in `$simd.vectorize(..)` so each level
/// compiles with its own target features.
#[cfg(test)]
macro_rules! for_each_simd_level {
    (|$name:ident, $simd:ident| $body:expr) => {{
        let level = fearless_simd::Level::new();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if let Some($simd) = level.as_sse2() {
                let $name = "sse2";
                $body;
            }
            if let Some($simd) = level.as_sse4_2() {
                let $name = "sse4.2";
                $body;
            }
            if let Some($simd) = level.as_avx2() {
                let $name = "avx2";
                $body;
            }
            if let Some($simd) = level.as_avx512() {
                let $name = "avx512";
                $body;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if let Some($simd) = level.as_neon() {
            let $name = "neon";
            $body;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if let Some($simd) = level.as_wasm_simd128() {
            let $name = "wasm-simd128";
            $body;
        }
    }};
}
#[cfg(test)]
pub(crate) use for_each_simd_level;
#[cfg(feature = "research")]
pub(crate) mod tonal_context;

#[cfg(feature = "research")]
pub(crate) mod felt_beat;
pub(crate) mod felt_config;
#[cfg(feature = "research")]
pub(crate) mod felt_input;
