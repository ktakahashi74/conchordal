//! core/landscape.rs — Data container for the psychoacoustic map (The Map).
//!
//! Stores perception scans and derives consonance and habituation views.
//! Audio analysis lives in the dorsal and spectral streams.

use crate::core::consonance_kernel::{ConsonanceKernel, ConsonanceRepresentationParams};
use crate::core::float::sanitize_nonnegative_finite;
use crate::core::harmonic_support;
use crate::core::log2space::{Log2Space, sample_scan_linear_log2};
use crate::core::meter::MeterState;
use crate::core::psycho_state::sanitize01;
use crate::core::spectral_history::SpectralHistorySnapshot;
use crate::core::stream::loo;
#[cfg(feature = "research")]
use crate::core::stream::loo::TonalObservation;
#[cfg(feature = "research")]
use crate::core::tonal_context::{self, pitch_set};
#[cfg(feature = "research")]
use crate::temporal_cognition::harmonic_relations;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct LandscapeParams {
    pub fs: f32,
    pub roughness_kernel: crate::core::roughness_kernel::RoughnessKernel,
    pub harmonicity_kernel: crate::core::harmonicity_kernel::HarmonicityKernel,
    pub consonance_kernel: ConsonanceKernel,
    pub consonance_representation: ConsonanceRepresentationParams,
    pub consonance_density_roughness_gain: f32,
    /// Valuation weight on roughness: scales the field kernel's roughness terms
    /// (`b`, `c`) and the density `rho`. 1.0 keeps the configured valuation; 0.0
    /// makes valuation ignore roughness. `roughness01` (the sensation) is untouched.
    pub roughness_aversion: f32,
    /// Valuation weight on the field's `a` term and exponent of density H01.
    /// Leaves the interaction term and H/R sensation unchanged.
    pub harmonicity_preference: f32,
    pub habituation: crate::core::habituation::HabituationParams,

    /// Exponent for subjective intensity (≈ specific loudness). Typical: 0.23
    pub loudness_exp: f32,
    /// Reference power for normalization. Tune to your signal scale.
    pub ref_power: f32,
    /// S6 subjective-intensity smoothing time constant [ms], default 10 ms.
    pub tau_ms: f32,

    /// Roughness normalization constant (k) for physiological saturation.
    /// Reference-normalized ratio x=1 maps to roughness01=1/(1+k).
    /// Larger k reduces roughness01 for the same reference ratio.
    pub roughness_k: f32,

    /// Reference f0 (Hz) for roughness shape normalization.
    pub roughness_ref_f0_hz: f32,
    /// ERB separation for the 2-peak reference stimulus.
    pub roughness_ref_sep_erb: f32,
    /// Mass split between the two reference peaks (peak A mass).
    pub roughness_ref_mass_split: f32,
    /// Epsilon for roughness normalization and mass checks.
    pub roughness_ref_eps: f32,
}

/// Upper bound on the roughness-aversion weight; keeps scaled coefficients finite.
pub const ROUGHNESS_AVERSION_MAX: f32 = 100.0;
/// Upper bound on the harmonicity-preference weight, matching roughness valuation.
pub const HARMONICITY_PREFERENCE_MAX: f32 = 100.0;

impl LandscapeParams {
    /// Every entry point applies aversion through here. Non-finite updates are
    /// ignored; finite ones are clamped to `[0, ROUGHNESS_AVERSION_MAX]`.
    /// Returns whether the stored weight changed.
    pub fn set_roughness_aversion(&mut self, w: f32) -> bool {
        if !w.is_finite() {
            return false;
        }
        let w = w.clamp(0.0, ROUGHNESS_AVERSION_MAX);
        let changed = w != self.roughness_aversion;
        self.roughness_aversion = w;
        changed
    }

    /// Ignores non-finite updates and clamps finite weights; returns whether changed.
    pub fn set_harmonicity_preference(&mut self, w: f32) -> bool {
        if !w.is_finite() {
            return false;
        }
        let w = w.clamp(0.0, HARMONICITY_PREFERENCE_MAX);
        let changed = w != self.harmonicity_preference;
        self.harmonicity_preference = w;
        changed
    }

    pub fn consonance_field_kernel(&self) -> ConsonanceKernel {
        let w = self.roughness_aversion;
        ConsonanceKernel {
            a: self.consonance_kernel.a * self.harmonicity_preference,
            b: self.consonance_kernel.b * w,
            c: self.consonance_kernel.c * w,
            ..self.consonance_kernel
        }
    }

    pub fn consonance_density_kernel(&self) -> ConsonanceKernel {
        ConsonanceKernel::density_with_rho(
            self.consonance_density_roughness_gain * self.roughness_aversion,
        )
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LandscapeUpdate {
    #[cfg(feature = "research")]
    pub research: ResearchLandscapeUpdate,
    pub roughness_aversion: Option<f32>,
    pub harmonicity_preference: Option<f32>,
    pub pitch_objective_mode: Option<PitchObjectiveMode>,
}

#[cfg(feature = "research")]
#[derive(Clone, Copy, Debug, Default)]
pub struct ResearchLandscapeUpdate {
    pub harmonic_relations_weight: Option<f64>,
    pub harmonic_continuation_weight: Option<f64>,
    pub support_preference: [Option<f64>; 3],
}

impl LandscapeUpdate {
    /// Overlay `later` on `self`: each field set in `later` wins.
    pub(crate) fn merge(&mut self, later: Self) {
        #[cfg(feature = "research")]
        for (out, value) in self
            .research
            .support_preference
            .iter_mut()
            .zip(later.research.support_preference)
        {
            if value.is_some() {
                *out = value;
            }
        }
        if later.roughness_aversion.is_some() {
            self.roughness_aversion = later.roughness_aversion;
        }
        if later.harmonicity_preference.is_some() {
            self.harmonicity_preference = later.harmonicity_preference;
        }
        #[cfg(feature = "research")]
        {
            if later.research.harmonic_relations_weight.is_some() {
                self.research.harmonic_relations_weight = later.research.harmonic_relations_weight;
            }
            if later.research.harmonic_continuation_weight.is_some() {
                self.research.harmonic_continuation_weight =
                    later.research.harmonic_continuation_weight;
            }
        }
        if later.pitch_objective_mode.is_some() {
            self.pitch_objective_mode = later.pitch_objective_mode;
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PitchObjectiveMode {
    #[default]
    Consonance,
    NegativeConsonance,
}

impl PitchObjectiveMode {
    #[inline]
    pub fn apply_consonance_score(self, score: f32) -> f32 {
        match self {
            Self::Consonance => score,
            Self::NegativeConsonance => -score,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct EcologyViews {
    pub(crate) sites: Vec<(u32, Arc<Landscape>)>,
    /// Exclusive render sample of this local observation.
    pub(crate) site_end: Option<u64>,
    pub(crate) site_resource_power: Option<Arc<[f32]>>,
    #[cfg(feature = "research")]
    pub(crate) research: ResearchEcologyViews,
    /// Self-excluded observations of every source that requested one.
    pub(crate) observations: Vec<loo::Observation>,
    pub(crate) spectral_history: Option<Arc<SpectralHistorySnapshot>>,
}

#[cfg(feature = "research")]
#[derive(Clone, Debug, Default)]
pub(crate) struct ResearchEcologyViews {
    pub(crate) tonal_observations: Vec<TonalObservation>,
    pub(crate) tonal_context: Option<Arc<tonal_context::Snapshot>>,
    pub(crate) pitch_set_weight: f64,
    pub(crate) pitch_set: Option<Arc<pitch_set::Snapshot>>,
}

impl EcologyViews {
    #[cfg(feature = "research")]
    pub(crate) fn listener_tonal_context(&self) -> Option<Option<f64>> {
        self.research
            .tonal_context
            .as_ref()
            .map(|state| state.observed)
    }

    #[cfg(not(feature = "research"))]
    #[inline(always)]
    pub(crate) fn listener_tonal_context(&self) -> Option<Option<f64>> {
        None
    }

    pub(crate) fn observation(&self, owner: loo::OwnerKey) -> Option<&loo::Observation> {
        // Analysis publishes snapshots sorted by the complete owner key.
        let slot = self
            .observations
            .binary_search_by_key(&owner, |o| o.owner)
            .ok()?;
        Some(&self.observations[slot])
    }
}

#[derive(Clone, Debug)]
pub(crate) struct HarmonicExtensions {
    #[cfg(feature = "research")]
    pub(crate) research: ResearchHarmonicExtensions,
    #[cfg(any(
        feature = "research",
        all(test, feature = "native", feature = "loo-diagnostic")
    ))]
    pub(crate) now_sample: u64,
    pub(crate) support_ref_power: f32,
    pub(crate) support_loudness_exp: f32,
    pub(crate) support: Option<Arc<harmonic_support::Snapshot>>,
}

#[cfg(feature = "research")]
#[derive(Clone, Debug, Default)]
pub(crate) struct ResearchHarmonicExtensions {
    pub(crate) recorder: Option<harmonic_relations::runtime::Recorder>,
    pub(crate) query_version: u64,
    pub(crate) relations_weight: f64,
    pub(crate) continuation_weight: f64,
    pub(crate) relations: Option<Arc<harmonic_relations::consumer::Decision>>,
    pub(crate) support_planned: bool,
    pub(crate) support_weights: harmonic_support::Weights,
}

impl HarmonicExtensions {
    #[cfg(feature = "research")]
    pub(crate) fn support_valued(&self) -> bool {
        self.research.support_weights.active()
    }

    #[cfg(not(feature = "research"))]
    #[inline(always)]
    pub(crate) fn support_valued(&self) -> bool {
        false
    }
}

impl Default for HarmonicExtensions {
    fn default() -> Self {
        Self {
            #[cfg(feature = "research")]
            research: Default::default(),

            #[cfg(any(
                feature = "research",
                all(test, feature = "native", feature = "loo-diagnostic")
            ))]
            now_sample: 0,

            support_ref_power: 1.,
            support_loudness_exp: 1.,

            support: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct AcousticField {
    pub(crate) space: Log2Space,
    /// Runtime copy of roughness-kernel center suppression width (ERB).
    /// Used by behavior-side crowding when sigma is synced to roughness settings.
    pub(crate) roughness_suppress_sigma_erb: f32,
    /// Runtime roughness kernel parameters for behavior-side crowding compensation.
    pub(crate) roughness_kernel_params: crate::core::roughness_kernel::KernelParams,
    /// perc_potential_R over log2 frequency.
    pub roughness: Vec<f32>,
    /// Raw shape for perc_potential_R normalization.
    pub roughness_shape_raw: Vec<f32>,
    /// Normalized perc_state_R in [0, 1].
    pub roughness01: Vec<f32>,
    /// perc_potential_H over log2 frequency.
    pub harmonicity: Vec<f32>,
    /// Normalized perc_state_H in [0, 1].
    pub harmonicity01: Vec<f32>,
    /// Layer 1: kernel output (unbounded).
    pub consonance_field_score: Vec<f32>,
    /// Layer 2: normalized level in [0, 1].
    pub consonance_field_level: Vec<f32>,
    /// Density axis: spawn mass before occupancy/mask.
    /// Computed as max(0, H01^w_H * (1 - rho * R01)); w_H=1 retains the bilinear path.
    pub consonance_density_mass: Vec<f32>,
    /// Density axis: normalized PMF for no-mask/default view.
    pub consonance_density: Vec<f32>,
    /// Field energy cache (`-score`) kept for diagnostics/tests/plots.
    pub consonance_field_energy: Vec<f32>,
    /// Effective (habituation-eroded) score read by movement/prediction.
    pub consonance_field_score_eff: Vec<f32>,
    /// Effective level derived from the eroded score.
    pub consonance_field_level_eff: Vec<f32>,
    /// Effective (eroded) density mass, source of the spawn PMF.
    pub consonance_density_mass_eff: Vec<f32>,
    /// perc_habituation_state_scan in [0,1] (copy of the worker-owned state).
    pub perc_habituation_state_scan: Vec<f32>,
    pub(crate) onset_habituation_state_scan: Arc<[f32]>,
    pub(crate) onset_habituation_end: u64,
    pub(crate) onset_habituation_known: bool,
    /// Level-neutral baseline used by score erosion (mirrors representation theta).
    pub(crate) consonance_theta: f32,
    pub(crate) consonance_representation: ConsonanceRepresentationParams,
    pub(crate) loudness_exp: f32,
    pub subjective_intensity: Vec<f32>,
    /// Physical mean-square power per bin (`AuditoryFrontEnd::linear_power_scan`);
    /// zero unless the stream publishes power.
    pub power_scan: Vec<f32>,
    /// perc_state_R (summary statistics).
    pub(crate) roughness01_scalar: f32,
    pub(crate) loudness_mass: f32,
    pub(crate) harmonicity_params: crate::core::harmonicity_kernel::HarmonicityParams,
    pub(crate) consonance_kernel: ConsonanceKernel,
    pub(crate) roughness_k: f32,
    pub(crate) roughness_ref_peak: f32,
    pub(crate) roughness_ref_eps: f32,
}

/// Pure data snapshot for UI and agent evaluation.
/// Values here are perceptual (`perc_*`) unless stated otherwise.
#[derive(Debug)]
pub struct Landscape {
    pub acoustic: AcousticField,
    pub(crate) ecology: EcologyViews,
    pub(crate) harmonic: HarmonicExtensions,
    pub pitch_objective_mode: PitchObjectiveMode,
    pub rhythm: MeterState,
}

impl Clone for Landscape {
    fn clone(&self) -> Self {
        self.clone_with_views(self.ecology.clone(), self.harmonic.clone())
    }
}

impl Landscape {
    /// The frame builder reads the live ecology before constructing the display snapshot.
    pub(crate) fn clone_for_ui(&self) -> Self {
        let mut harmonic = HarmonicExtensions::default();
        harmonic.support_ref_power = self.harmonic.support_ref_power;
        harmonic.support_loudness_exp = self.harmonic.support_loudness_exp;
        harmonic.support = self.harmonic.support.clone();
        #[cfg(feature = "research")]
        {
            harmonic.research.support_planned = self.harmonic.research.support_planned;
            harmonic.research.support_weights = self.harmonic.research.support_weights;
        }
        self.clone_with_views(EcologyViews::default(), harmonic)
    }

    fn clone_with_views(&self, ecology: EcologyViews, harmonic: HarmonicExtensions) -> Self {
        Self {
            ecology,
            harmonic,
            acoustic: self.acoustic.clone(),
            pitch_objective_mode: self.pitch_objective_mode,
            rhythm: self.rhythm,
        }
    }

    #[cfg(feature = "research")]
    /// Retain the inputs for a queued sustained pitch decision until its sample is executed.
    pub(crate) fn copy_sequence_pitch_inputs(&mut self, field: &Self) {
        let acoustic = &field.acoustic;
        let space = &acoustic.space;
        if self.acoustic.space.centers_log2 != space.centers_log2
            || self.acoustic.space.fmax != space.fmax
        {
            self.resize_to_space(space.clone());
        }
        let stored = &mut self.acoustic;
        stored
            .consonance_field_score_eff
            .clone_from(&acoustic.consonance_field_score_eff);
        stored
            .perc_habituation_state_scan
            .clone_from(&acoustic.perc_habituation_state_scan);
        stored
            .subjective_intensity
            .clone_from(&acoustic.subjective_intensity);
        stored.roughness01.clone_from(&acoustic.roughness01);
        stored.harmonicity01.clone_from(&acoustic.harmonicity01);
        stored.consonance_theta = acoustic.consonance_theta;
        stored.consonance_representation = acoustic.consonance_representation;
        stored.consonance_kernel = acoustic.consonance_kernel;
        stored.roughness_suppress_sigma_erb = acoustic.roughness_suppress_sigma_erb;
        stored.roughness_kernel_params = acoustic.roughness_kernel_params;
        stored.harmonicity_params = acoustic.harmonicity_params;
        stored.roughness_k = acoustic.roughness_k;
        stored.roughness_ref_peak = acoustic.roughness_ref_peak;
        stored.roughness_ref_eps = acoustic.roughness_ref_eps;
        stored
            .onset_habituation_state_scan
            .clone_from(&acoustic.onset_habituation_state_scan);
        stored.onset_habituation_end = acoustic.onset_habituation_end;
        stored.onset_habituation_known = acoustic.onset_habituation_known;
        self.pitch_objective_mode = field.pitch_objective_mode;
        self.rhythm = field.rhythm;
        self.harmonic.clone_from(&field.harmonic);
        {
            self.ecology
                .research
                .pitch_set
                .clone_from(&field.ecology.research.pitch_set);
        }
        {
            self.ecology.research.pitch_set_weight = field.ecology.research.pitch_set_weight;
        }
        {
            self.ecology
                .research
                .tonal_context
                .clone_from(&field.ecology.research.tonal_context);
        }
        {
            self.ecology
                .research
                .tonal_observations
                .clone_from(&field.ecology.research.tonal_observations);
        }
        self.ecology.site_end = field.ecology.site_end;

        // Reuse site storage without retaining the live site's Arc across analysis updates.
        let sites = &mut self.ecology.sites;
        sites.retain(|(id, _)| field.ecology.sites.iter().any(|(live, _)| live == id));
        for (id, site) in &field.ecology.sites {
            let cached_index = sites
                .iter()
                .position(|(cached, _)| cached == id)
                .unwrap_or_else(|| {
                    let index = sites.len();
                    sites.push((*id, Arc::new(Self::new(site.acoustic.space.clone()))));
                    index
                });
            Arc::get_mut(&mut sites[cached_index].1)
                .expect("sequence pitch snapshot owns its site")
                .copy_sequence_pitch_inputs(site);
        }
    }

    /// Nominal single-partial density when no spectral self-report is available.
    pub(crate) fn support_single_density(&self, amp: f32) -> f32 {
        (0.5 * amp.max(0.).powi(2) / self.harmonic.support_ref_power.max(1e-12))
            .powf(self.harmonic.support_loudness_exp)
    }

    pub(crate) fn set_analysis_metadata(
        &mut self,
        roughness: crate::core::roughness_kernel::KernelParams,
        harmonicity: crate::core::harmonicity_kernel::HarmonicityParams,
        consonance: ConsonanceKernel,
        k: f32,
        ref_peak: f32,
        eps: f32,
    ) {
        let acoustic = &mut self.acoustic;
        acoustic.roughness_suppress_sigma_erb = roughness.suppress_sigma_erb.max(1e-6);
        acoustic.roughness_kernel_params = roughness;
        acoustic.harmonicity_params = harmonicity;
        acoustic.consonance_kernel = consonance;
        acoustic.roughness_k = k;
        acoustic.roughness_ref_peak = ref_peak;
        acoustic.roughness_ref_eps = eps;
    }

    pub fn new(space: Log2Space) -> Self {
        let n = space.n_bins();
        Self {
            acoustic: AcousticField {
                space,
                roughness_suppress_sigma_erb: 0.06,
                roughness_kernel_params: crate::core::roughness_kernel::KernelParams::default(),
                roughness: vec![0.0; n],
                roughness_shape_raw: vec![0.0; n],
                roughness01: vec![0.0; n],
                harmonicity: vec![0.0; n],
                harmonicity01: vec![0.0; n],
                consonance_field_score: vec![0.0; n],
                consonance_field_level: vec![0.0; n],
                consonance_density_mass: vec![0.0; n],
                consonance_density: vec![0.0; n],
                consonance_field_energy: vec![0.0; n],
                consonance_field_score_eff: vec![0.0; n],
                consonance_field_level_eff: vec![0.0; n],
                consonance_density_mass_eff: vec![0.0; n],
                perc_habituation_state_scan: vec![0.0; n],
                onset_habituation_state_scan: Arc::from([]),
                onset_habituation_end: 0,
                onset_habituation_known: false,
                consonance_theta: 0.0,
                consonance_representation: ConsonanceRepresentationParams::default(),
                loudness_exp: 1.0,
                subjective_intensity: vec![0.0; n],
                power_scan: vec![0.0; n],
                roughness01_scalar: 0.0,
                loudness_mass: 0.0,
                harmonicity_params: crate::core::harmonicity_kernel::HarmonicityParams::default(),
                consonance_kernel: ConsonanceKernel::default(),
                roughness_k: 1.0,
                roughness_ref_peak: 1.0,
                roughness_ref_eps: 1e-6,
            },
            ecology: EcologyViews::default(),
            harmonic: HarmonicExtensions::default(),
            pitch_objective_mode: PitchObjectiveMode::Consonance,
            rhythm: MeterState::default(),
        }
    }

    pub fn resize_to_space(&mut self, space: Log2Space) {
        let acoustic = &mut self.acoustic;
        acoustic.onset_habituation_state_scan = Arc::from([]);
        acoustic.onset_habituation_end = 0;
        acoustic.onset_habituation_known = false;
        self.ecology.spectral_history = None;
        self.ecology.observations.clear();
        #[cfg(feature = "research")]
        {
            self.ecology.research.tonal_context = None;
            self.ecology.research.tonal_observations.clear();
        }
        let n = space.n_bins();
        acoustic.space = space;
        acoustic.roughness.resize(n, 0.0);
        acoustic.roughness_shape_raw.resize(n, 0.0);
        acoustic.roughness01.resize(n, 0.0);
        acoustic.harmonicity.resize(n, 0.0);
        acoustic.harmonicity01.resize(n, 0.0);
        acoustic.consonance_field_score.resize(n, 0.0);
        acoustic.consonance_field_level.resize(n, 0.0);
        acoustic.consonance_density_mass.resize(n, 0.0);
        acoustic.consonance_density.resize(n, 0.0);
        acoustic.consonance_field_energy.resize(n, 0.0);
        acoustic.consonance_field_score_eff.resize(n, 0.0);
        acoustic.consonance_field_level_eff.resize(n, 0.0);
        acoustic.consonance_density_mass_eff.resize(n, 0.0);
        acoustic.perc_habituation_state_scan.resize(n, 0.0);
        acoustic.subjective_intensity.resize(n, 0.0);
        acoustic.power_scan.resize(n, 0.0);
    }

    fn assert_scan_lengths(&self) {
        let acoustic = &self.acoustic;
        acoustic
            .space
            .assert_scan_len_named(&acoustic.roughness, "roughness");
        acoustic
            .space
            .assert_scan_len_named(&acoustic.roughness_shape_raw, "roughness_shape_raw");
        acoustic
            .space
            .assert_scan_len_named(&acoustic.roughness01, "roughness01");
        acoustic
            .space
            .assert_scan_len_named(&acoustic.harmonicity, "harmonicity");
        acoustic
            .space
            .assert_scan_len_named(&acoustic.harmonicity01, "harmonicity01");
        acoustic
            .space
            .assert_scan_len_named(&acoustic.consonance_field_score, "consonance_field_score");
        acoustic
            .space
            .assert_scan_len_named(&acoustic.consonance_field_level, "consonance_field_level");
        acoustic
            .space
            .assert_scan_len_named(&acoustic.consonance_density_mass, "consonance_density_mass");
        acoustic
            .space
            .assert_scan_len_named(&acoustic.consonance_density, "consonance_density");
        acoustic
            .space
            .assert_scan_len_named(&acoustic.consonance_field_energy, "consonance_field_energy");
        acoustic.space.assert_scan_len_named(
            &acoustic.consonance_field_score_eff,
            "consonance_field_score_eff",
        );
        acoustic.space.assert_scan_len_named(
            &acoustic.consonance_field_level_eff,
            "consonance_field_level_eff",
        );
        acoustic.space.assert_scan_len_named(
            &acoustic.consonance_density_mass_eff,
            "consonance_density_mass_eff",
        );
        acoustic.space.assert_scan_len_named(
            &acoustic.perc_habituation_state_scan,
            "perc_habituation_state_scan",
        );
        acoustic
            .space
            .assert_scan_len_named(&acoustic.subjective_intensity, "subjective_intensity");
        acoustic
            .space
            .assert_scan_len_named(&acoustic.power_scan, "power_scan");
    }

    /// Layer 1 score. Prefer `evaluate_pitch_level` for normalized usage.
    pub fn evaluate_pitch_score(&self, freq_hz: f32) -> f32 {
        self.assert_scan_lengths();
        self.sample_linear(&self.acoustic.consonance_field_score_eff, freq_hz)
    }

    /// Layer 1 score in log2 coordinates. Unbounded; see `evaluate_pitch_level`
    /// for the `[0,1]` view.
    pub fn evaluate_pitch_score_log2(&self, log_freq: f32) -> f32 {
        self.assert_scan_lengths();
        self.sample_linear_log2(&self.acoustic.consonance_field_score_eff, log_freq)
    }

    pub fn evaluate_pitch_level(&self, freq_hz: f32) -> f32 {
        self.assert_scan_lengths();
        self.sample_linear(&self.acoustic.consonance_field_level_eff, freq_hz)
            .clamp(0.0, 1.0)
    }

    pub fn freq_bounds_log2(&self) -> (f32, f32) {
        (
            self.acoustic.space.fmin.log2(),
            self.acoustic.space.fmax.log2(),
        )
    }

    pub(crate) fn at_site(&self, id: u32) -> &Self {
        if self.ecology.sites.is_empty() {
            return self;
        }
        self.ecology
            .sites
            .iter()
            .find(|(site, _)| *site == id)
            .expect("prepared receiver for live reader")
            .1
            .as_ref()
    }

    pub fn recompute_consonance(&mut self, params: &LandscapeParams) {
        for (_, local) in &mut self.ecology.sites {
            Arc::make_mut(local).recompute_consonance(params);
        }
        self.harmonic.support_ref_power = params.ref_power;
        self.harmonic.support_loudness_exp = params.loudness_exp.max(0.01);
        for observation in &mut self.ecology.observations {
            observation.revalue(&self.acoustic.space, params);
        }
        self.assert_scan_lengths();

        let n = self.acoustic.consonance_field_score.len();
        let perc_h_pot_scan = &self.acoustic.harmonicity;
        crate::core::psycho_state::h_pot_scan_to_h_state01_scan(
            perc_h_pot_scan,
            1.0,
            &mut self.acoustic.harmonicity01,
        );

        self.recompute_consonance_field(params);
        self.recompute_consonance_density_mass(params);
        for i in 0..n {
            self.acoustic.consonance_density[i] = self.acoustic.consonance_density_mass[i];
        }
        normalize_or_uniform(&mut self.acoustic.consonance_density[..n], None);

        // Seed effective views to raw (identity) until apply_habituation runs.
        self.acoustic
            .consonance_field_score_eff
            .copy_from_slice(&self.acoustic.consonance_field_score);
        self.acoustic
            .consonance_field_level_eff
            .copy_from_slice(&self.acoustic.consonance_field_level);
        self.acoustic
            .consonance_density_mass_eff
            .copy_from_slice(&self.acoustic.consonance_density_mass);
    }

    /// Apply a habituation state to the raw kernel outputs, producing the
    /// effective views the consumers read. `h[i] == 0` is identity.
    /// Range-local spawn sampling normalizes the effective mass when needed;
    /// `consonance_density` remains the base PMF.
    pub fn apply_habituation(
        &mut self,
        h: &[f32],
        theta: f32,
        repr: &ConsonanceRepresentationParams,
    ) {
        self.assert_scan_lengths();
        let acoustic = &mut self.acoustic;
        acoustic
            .space
            .assert_scan_len_named(h, "habituation_state_scan");
        let n = acoustic.consonance_field_score.len();
        acoustic.consonance_theta = theta;
        acoustic.consonance_representation = *repr;
        for i in 0..n {
            let hi = h[i];
            acoustic.perc_habituation_state_scan[i] = hi.clamp(0.0, 1.0);
            let score_eff = crate::core::habituation::erode_score(
                acoustic.consonance_field_score[i],
                hi,
                theta,
            );
            acoustic.consonance_field_score_eff[i] = score_eff;
            acoustic.consonance_field_level_eff[i] = repr.level(score_eff);
            acoustic.consonance_density_mass_eff[i] =
                crate::core::habituation::erode_mass(acoustic.consonance_density_mass[i], hi);
        }
    }

    fn recompute_consonance_field(&mut self, params: &LandscapeParams) {
        let acoustic = &mut self.acoustic;
        acoustic.consonance_representation = params.consonance_representation;
        let n = acoustic.consonance_field_score.len();
        let kernel = params.consonance_field_kernel();
        for i in 0..n {
            let h01 = sanitize01(acoustic.harmonicity01[i]);
            let r01 = sanitize01(acoustic.roughness01[i]);
            let score = kernel.score(h01, r01);
            acoustic.consonance_field_score[i] = score;
            acoustic.consonance_field_level[i] = params.consonance_representation.level(score);
            acoustic.consonance_field_energy[i] = params.consonance_representation.energy(score);
        }
    }

    fn recompute_consonance_density_mass(&mut self, params: &LandscapeParams) {
        let acoustic = &mut self.acoustic;
        consonance_density_mass_scan(
            &acoustic.space,
            params.consonance_density_kernel(),
            params.harmonicity_preference,
            &acoustic.harmonicity01,
            &acoustic.roughness01,
            &mut acoustic.consonance_density_mass,
        );
    }

    pub fn build_consonance_density(&self, occupied: &[bool], out: &mut [f32]) {
        self.assert_scan_lengths();
        let acoustic = &self.acoustic;
        assert_eq!(
            occupied.len(),
            acoustic.consonance_density_mass.len(),
            "occupied scan length mismatch"
        );
        assert_eq!(
            out.len(),
            acoustic.consonance_density_mass.len(),
            "output scan length mismatch"
        );
        if out.is_empty() {
            return;
        }
        let n = out.len();

        let occupied_n = &occupied[..n];
        let out_n = &mut out[..n];
        let mut unoccupied_count = 0usize;
        for i in 0..n {
            let is_occupied = occupied_n[i];
            if !is_occupied {
                unoccupied_count += 1;
            }
            out_n[i] = if is_occupied {
                0.0
            } else {
                acoustic.consonance_density_mass[i]
            };
        }
        normalize_or_uniform(out_n, Some((occupied_n, unoccupied_count)));
    }

    fn sample_linear(&self, data: &[f32], freq_hz: f32) -> f32 {
        sample_scan_linear_log2(&self.acoustic.space, data, freq_hz)
    }

    pub(crate) fn sample_linear_log2(&self, data: &[f32], log_freq: f32) -> f32 {
        self.acoustic
            .space
            .assert_scan_len_named(data, "sample_linear_log2");
        let (lo, hi) = self.freq_bounds_log2();
        if !log_freq.is_finite() || log_freq < lo || log_freq > hi {
            return 0.0;
        }
        // Round-trip at the declared edges must not put a valid log2 pitch outside.
        let hz = 2.0f32
            .powf(log_freq)
            .clamp(self.acoustic.space.fmin, self.acoustic.space.fmax);
        self.sample_linear(data, hz)
    }
}

/// Sanitizes `out` in place and scales it to sum 1.
///
/// When the total is unusable (zero or non-finite), falls back to a uniform PMF:
/// over the unoccupied bins when `mask` is `Some((occupied, unoccupied_count))` and
/// at least one bin is free, otherwise over every bin. `None` means no occupancy
/// constraint; it is passed instead of a materialized all-free mask to keep the
/// per-hop callers allocation-free.
fn normalize_or_uniform(out: &mut [f32], mask: Option<(&[bool], usize)>) {
    if let Some((occupied, _)) = mask {
        assert_eq!(out.len(), occupied.len(), "mask/output length mismatch");
    }

    let mut sum = 0.0f32;
    for v in out.iter_mut() {
        *v = sanitize_nonnegative_finite(*v);
        sum += *v;
    }
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for v in out.iter_mut() {
            *v *= inv;
        }
        return;
    }

    if let Some((occupied, unoccupied_count)) = mask
        && unoccupied_count > 0
    {
        let uniform = 1.0 / unoccupied_count as f32;
        for (v, &is_occupied) in out.iter_mut().zip(occupied) {
            *v = if is_occupied { 0.0 } else { uniform };
        }
        return;
    }
    if !out.is_empty() {
        out.fill(1.0 / out.len() as f32);
    }
}

impl Default for Landscape {
    fn default() -> Self {
        Self::new(Log2Space::new(1.0, 2.0, 1))
    }
}

/// Density mass from H01 and R01 scans. Shared by the mixed Landscape and Rain
/// observations so both use one formula.
pub fn consonance_density_mass_scan(
    space: &Log2Space,
    density_kernel: ConsonanceKernel,
    harmonicity_preference: f32,
    h01_scan: &[f32],
    r01_scan: &[f32],
    mass_scan: &mut [f32],
) {
    space.assert_scan_len_named(h01_scan, "h01_scan");
    space.assert_scan_len_named(r01_scan, "r01_scan");
    space.assert_scan_len_named(mass_scan, "mass_scan");
    for ((mass, &h), &r) in mass_scan.iter_mut().zip(h01_scan).zip(r01_scan) {
        let h01 = sanitize01(h);
        let r01 = sanitize01(r);
        // Preserve the original arithmetic at the neutral weight, including H01=0.
        let weighted_h = if harmonicity_preference == 1.0 {
            h01
        } else {
            h01.powf(harmonicity_preference)
        };
        *mass = sanitize_nonnegative_finite(density_kernel.score(weighted_h, r01));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::consonance_kernel::{ConsonanceKernel, ConsonanceRepresentationParams};
    use crate::core::harmonicity_kernel::{HarmonicityKernel, HarmonicityParams};
    use crate::core::roughness_kernel::{KernelParams, RoughnessKernel};

    fn build_params(space: &Log2Space) -> LandscapeParams {
        LandscapeParams {
            fs: 48_000.0,
            roughness_kernel: RoughnessKernel::new(KernelParams::default(), 0.005),
            harmonicity_kernel: HarmonicityKernel::new(space, HarmonicityParams::default()),
            consonance_kernel: ConsonanceKernel::default(),
            consonance_representation: ConsonanceRepresentationParams::default(),
            consonance_density_roughness_gain: 1.0,
            roughness_aversion: 1.0,
            harmonicity_preference: 1.0,
            habituation: crate::core::habituation::HabituationParams::default(),
            loudness_exp: 1.0,
            ref_power: 1.0,
            tau_ms: 1.0,
            roughness_k: 1.0,
            roughness_ref_f0_hz: 1000.0,
            roughness_ref_sep_erb: 0.25,
            roughness_ref_mass_split: 0.5,
            roughness_ref_eps: 1e-12,
        }
    }

    #[test]
    fn apply_habituation_zero_state_is_identity() {
        let space = Log2Space::new(55.0, 1760.0, 12);
        let mut ls = Landscape::new(space);
        let n = ls.acoustic.space.n_bins();
        for i in 0..n {
            ls.acoustic.consonance_field_score[i] = 0.8;
            ls.acoustic.consonance_density_mass[i] = 0.5;
        }
        let repr = ConsonanceRepresentationParams {
            beta: 2.0,
            theta: 0.0,
        };
        let zeros = vec![0.0f32; n];
        ls.apply_habituation(&zeros, repr.theta, &repr);
        for i in 0..n {
            assert!((ls.acoustic.consonance_field_score_eff[i] - 0.8).abs() < 1e-6);
            assert!((ls.acoustic.consonance_density_mass_eff[i] - 0.5).abs() < 1e-6);
        }
    }

    #[test]
    fn apply_habituation_full_state_relaxes_to_theta_and_zero_mass() {
        let space = Log2Space::new(55.0, 1760.0, 12);
        let mut ls = Landscape::new(space);
        let n = ls.acoustic.space.n_bins();
        for i in 0..n {
            ls.acoustic.consonance_field_score[i] = 0.8;
            ls.acoustic.consonance_density_mass[i] = 0.5;
        }
        let repr = ConsonanceRepresentationParams {
            beta: 2.0,
            theta: 0.1,
        };
        let ones = vec![1.0f32; n];
        ls.apply_habituation(&ones, repr.theta, &repr);
        for i in 0..n {
            assert!((ls.acoustic.consonance_field_score_eff[i] - 0.1).abs() < 1e-6);
            assert!(ls.acoustic.consonance_density_mass_eff[i].abs() < 1e-6);
            assert!((ls.acoustic.perc_habituation_state_scan[i] - 1.0).abs() < 1e-6);
        }
        let mid = ls.acoustic.space.centers_hz[n / 2];
        assert!((ls.evaluate_pitch_score(mid) - 0.1).abs() < 1e-3);
    }

    #[test]
    fn consonance_field_level_stays_in_range() {
        let params = build_params(&Log2Space::new(100.0, 400.0, 12));
        let h01 = [0.0f32, 0.5, 1.0];
        let r01 = [0.0f32, 0.4, 1.0];
        for &h in &h01 {
            for &r in &r01 {
                let score = params.consonance_kernel.score(h, r);
                let level = params.consonance_representation.level(score);
                assert!((0.0..=1.0).contains(&level));
            }
        }
    }

    #[test]
    fn evaluate_pitch_level_uses_effective_consonance_field_level() {
        let mut landscape = Landscape::new(Log2Space::new(100.0, 400.0, 12));
        landscape.acoustic.consonance_field_score.fill(10.0);
        landscape.acoustic.consonance_field_level_eff.fill(0.3);
        let val = landscape.evaluate_pitch_level(200.0);
        assert!((val - 0.3).abs() < 1e-6, "val={val}");
    }

    #[test]
    fn evaluate_pitch_level_is_clamped() {
        let mut landscape = Landscape::new(Log2Space::new(100.0, 400.0, 12));
        landscape.acoustic.consonance_field_level_eff.fill(1.2);
        let val = landscape.evaluate_pitch_level(200.0);
        assert!((val - 1.0).abs() < 1e-6, "val={val}");
    }

    #[test]
    fn pitch_sampling_agrees_in_hz_and_log2_including_outside_space() {
        let mut landscape = Landscape::new(Log2Space::new(100.0, 400.0, 12));
        for (i, value) in landscape
            .acoustic
            .consonance_field_score_eff
            .iter_mut()
            .enumerate()
        {
            *value = 0.25 + i as f32 * 0.02;
        }
        for hz in [
            1.0_f32, 99.0, 100.0, 141.0, 200.0, 399.0, 400.0, 401.0, 1e10,
        ] {
            assert_eq!(
                landscape.evaluate_pitch_score(hz).to_bits(),
                landscape.evaluate_pitch_score_log2(hz.log2()).to_bits(),
                "hz={hz}"
            );
        }
        for log_freq in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, -1000.0, 1000.0] {
            assert_eq!(landscape.evaluate_pitch_score_log2(log_freq), 0.0);
        }
    }

    #[test]
    #[should_panic(expected = "scan length mismatch: sample_linear_log2")]
    fn sample_linear_log2_checks_length_before_invalid_frequency() {
        let landscape = Landscape::default();
        landscape.sample_linear_log2(&[], f32::NAN);
    }

    #[test]
    fn habituation_keeps_the_base_density_pmf() {
        let space = Log2Space::new(100.0, 400.0, 12);
        let mut landscape = Landscape::new(space.clone());
        landscape.acoustic.harmonicity.fill(0.8);
        landscape.recompute_consonance(&build_params(&space));
        let base = landscape.acoustic.consonance_density.clone();
        let state = vec![0.5; space.n_bins()];
        landscape.apply_habituation(&state, 0.0, &ConsonanceRepresentationParams::default());
        assert_eq!(landscape.acoustic.consonance_density, base);
        assert!(
            landscape
                .acoustic
                .consonance_density_mass_eff
                .iter()
                .zip(&landscape.acoustic.consonance_density_mass)
                .all(|(eff, raw)| *eff == 0.5 * raw)
        );
    }

    #[test]
    fn consonance_level_matches_kernel_and_representation() {
        let space = Log2Space::new(100.0, 400.0, 12);
        let params = build_params(&space);
        let mut landscape = Landscape::new(space);
        let n = landscape.acoustic.roughness01.len();
        landscape.acoustic.harmonicity = vec![0.25; n];
        landscape.acoustic.roughness = vec![0.0; n];
        landscape.acoustic.roughness01 = vec![0.4; n];
        landscape.recompute_consonance(&params);

        for i in 0..n {
            let h = landscape.acoustic.harmonicity01[i].clamp(0.0, 1.0);
            let r = landscape.acoustic.roughness01[i].clamp(0.0, 1.0);
            let score = params.consonance_kernel.score(h, r);
            let expected = params.consonance_representation.level(score);
            let got = landscape.acoustic.consonance_field_level[i];
            assert!(
                (got - expected).abs() < 1e-6,
                "i={i} got={got} expected={expected}"
            );
        }
    }

    #[test]
    fn roughness_aversion_scales_valuation_not_sensation() {
        let space = Log2Space::new(100.0, 400.0, 12);
        let mut params = build_params(&space);
        params.consonance_density_roughness_gain = 0.8;
        let mut landscape = Landscape::new(space);
        let n = landscape.acoustic.roughness01.len();
        landscape.acoustic.harmonicity = vec![0.6; n];
        landscape.acoustic.roughness01 = vec![0.5; n];

        landscape.recompute_consonance(&params);
        let h = landscape.acoustic.harmonicity01[0];
        let density_base =
            ConsonanceKernel::density_with_rho(params.consonance_density_roughness_gain);
        for i in 0..n {
            let (hi, ri) = (
                landscape.acoustic.harmonicity01[i],
                landscape.acoustic.roughness01[i],
            );
            assert_eq!(
                landscape.acoustic.consonance_field_score[i].to_bits(),
                params.consonance_kernel.score(hi, ri).to_bits(),
                "default weight must reproduce the configured field kernel bit-exact"
            );
            assert_eq!(
                landscape.acoustic.consonance_density_mass[i].to_bits(),
                density_base.score(hi, ri).max(0.0).to_bits(),
                "default weight must reproduce the configured density kernel bit-exact"
            );
        }
        let r01_before = landscape.acoustic.roughness01.clone();

        params.roughness_aversion = 0.0;
        landscape.recompute_consonance(&params);
        assert_eq!(landscape.acoustic.roughness01, r01_before);
        let k = params.consonance_kernel;
        assert!((landscape.acoustic.consonance_field_score[0] - (k.a * h + k.d)).abs() < 1e-6);
        assert!((landscape.acoustic.consonance_density_mass[0] - h).abs() < 1e-6);

        params.roughness_aversion = 2.0;
        landscape.recompute_consonance(&params);
        let doubled = k.a * h + 2.0 * (k.b * 0.5 + k.c * h * 0.5) + k.d;
        assert!((landscape.acoustic.consonance_field_score[0] - doubled).abs() < 1e-6);
        assert!(
            (landscape.acoustic.consonance_density_mass[0] - h * (1.0 - 1.6 * 0.5)).abs() < 1e-6
        );
    }

    #[test]
    fn harmonicity_preference_neutral_preserves_all_valuation_views_bit_exact() {
        let space = Log2Space::new(100.0, 400.0, 12);
        let mut params = build_params(&space);
        let mut landscape = Landscape::new(space);
        let grid = [0.0, f32::MIN_POSITIVE, 0.01, 0.25, 0.4, 0.8, 1.0];
        for configured in [
            params.consonance_kernel,
            ConsonanceKernel {
                a: 0.73,
                b: -0.6,
                c: 0.4,
                d: -0.1,
            },
        ] {
            params.consonance_kernel = configured;
            for aversion in [0.0, 0.3, 1.0, 100.0] {
                params.set_roughness_aversion(aversion);
                // The pre-HV-1 field and density construction, without the new control.
                let old_field = ConsonanceKernel {
                    b: configured.b * aversion,
                    c: configured.c * aversion,
                    ..configured
                };
                let old_density = ConsonanceKernel::density_with_rho(
                    params.consonance_density_roughness_gain * aversion,
                );
                for h in grid {
                    for r in grid {
                        landscape.acoustic.harmonicity.fill(h);
                        landscape.acoustic.roughness01.fill(r);
                        landscape.recompute_consonance(&params);
                        let score = old_field.score(h, r);
                        let level = params.consonance_representation.level(score);
                        let mass = sanitize_nonnegative_finite(old_density.score(h, r));
                        for (actual, expected) in [
                            (landscape.acoustic.consonance_field_score[0], score),
                            (landscape.acoustic.consonance_field_level[0], level),
                            (
                                landscape.acoustic.consonance_field_energy[0],
                                params.consonance_representation.energy(score),
                            ),
                            (landscape.acoustic.consonance_density_mass[0], mass),
                            (landscape.acoustic.consonance_field_score_eff[0], score),
                            (landscape.acoustic.consonance_field_level_eff[0], level),
                            (landscape.acoustic.consonance_density_mass_eff[0], mass),
                        ] {
                            assert_eq!(
                                actual.to_bits(),
                                expected.to_bits(),
                                "H={h} R={r} aversion={aversion}"
                            );
                        }
                        for habituation in [0.0, 0.25, 1.0] {
                            landscape.apply_habituation(
                                &vec![habituation; landscape.acoustic.space.n_bins()],
                                params.consonance_representation.theta,
                                &params.consonance_representation,
                            );
                            let old_score_eff = crate::core::habituation::erode_score(
                                score,
                                habituation,
                                params.consonance_representation.theta,
                            );
                            for (actual, expected) in [
                                (
                                    landscape.acoustic.consonance_field_score_eff[0],
                                    old_score_eff,
                                ),
                                (
                                    landscape.acoustic.consonance_field_level_eff[0],
                                    params.consonance_representation.level(old_score_eff),
                                ),
                                (
                                    landscape.acoustic.consonance_density_mass_eff[0],
                                    crate::core::habituation::erode_mass(mass, habituation),
                                ),
                            ] {
                                assert_eq!(actual.to_bits(), expected.to_bits());
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn harmonicity_preference_zero_retains_interaction_and_removes_density_h_dependence() {
        let space = Log2Space::new(100.0, 400.0, 12);
        let mut params = build_params(&space);
        params.set_roughness_aversion(0.5);
        params.set_harmonicity_preference(0.0);
        let mut landscape = Landscape::new(space);
        let k = params.consonance_kernel;
        for r in [0.0, 0.2, 0.8, 1.0] {
            let expected_mass = 1.0 - 0.5 * r;
            for h in [0.0, 0.4, 0.8, 1.0] {
                landscape.acoustic.harmonicity.fill(h);
                landscape.acoustic.roughness01.fill(r);
                landscape.recompute_consonance(&params);
                let expected_score = k.b * 0.5 * r + k.c * 0.5 * h * r + k.d;
                assert_eq!(
                    landscape.acoustic.consonance_field_score[0].to_bits(),
                    expected_score.to_bits()
                );
                assert_eq!(
                    landscape.acoustic.consonance_density_mass[0].to_bits(),
                    expected_mass.to_bits()
                );
            }
        }
    }

    #[test]
    fn harmonicity_preference_concentrates_density_without_changing_sensation() {
        let space = Log2Space::new(100.0, 400.0, 12);
        let mut params = build_params(&space);
        let mut landscape = Landscape::new(space);
        landscape.acoustic.harmonicity.fill(0.4);
        landscape.acoustic.harmonicity[0] = 0.8;
        landscape.acoustic.roughness01.fill(0.2);
        landscape.recompute_consonance(&params);
        let h_before = landscape.acoustic.harmonicity01.clone();
        let r_before = landscape.acoustic.roughness01.clone();
        let mut previous_ratio = 0.0;
        for weight in [0.0, 0.5, 1.0, 2.0, HARMONICITY_PREFERENCE_MAX] {
            params.set_harmonicity_preference(weight);
            landscape.recompute_consonance(&params);
            let ratio = landscape.acoustic.consonance_density_mass[0]
                / landscape.acoustic.consonance_density_mass[1];
            assert!(ratio > previous_ratio, "weight={weight}, ratio={ratio}");
            previous_ratio = ratio;
            assert!(
                landscape
                    .acoustic
                    .harmonicity01
                    .iter()
                    .zip(&h_before)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            assert!(
                landscape
                    .acoustic
                    .roughness01
                    .iter()
                    .zip(&r_before)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            assert!(
                landscape
                    .acoustic
                    .consonance_density_mass
                    .iter()
                    .all(|x| x.is_finite() && *x >= 0.0)
            );
        }
    }

    #[test]
    fn set_harmonicity_preference_validates_and_reports_changes() {
        let space = Log2Space::new(100.0, 400.0, 12);
        let mut params = build_params(&space);
        assert!(!params.set_harmonicity_preference(1.0));
        for w in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(!params.set_harmonicity_preference(w));
            assert_eq!(params.harmonicity_preference, 1.0);
        }
        assert!(params.set_harmonicity_preference(1.0 + 1.0e-6));
        assert!(params.set_harmonicity_preference(-3.0));
        assert_eq!(params.harmonicity_preference, 0.0);
        assert!(params.set_harmonicity_preference(f32::MAX));
        assert_eq!(params.harmonicity_preference, HARMONICITY_PREFERENCE_MAX);
        assert!(params.consonance_field_kernel().a.is_finite());
    }

    #[test]
    fn set_roughness_aversion_validates_and_reports_changes() {
        let space = Log2Space::new(100.0, 400.0, 12);
        let mut params = build_params(&space);
        assert!(!params.set_roughness_aversion(1.0), "unchanged value");
        assert!(!params.set_roughness_aversion(f32::NAN));
        assert!(!params.set_roughness_aversion(f32::INFINITY));
        assert_eq!(params.roughness_aversion, 1.0);
        assert!(
            params.set_roughness_aversion(1.0 + 1.0e-6),
            "small changes count"
        );
        assert!(params.set_roughness_aversion(-3.0));
        assert_eq!(params.roughness_aversion, 0.0);
        assert!(params.set_roughness_aversion(1.0e9));
        assert_eq!(params.roughness_aversion, ROUGHNESS_AVERSION_MAX);
        let k = params.consonance_field_kernel();
        assert!(k.b.is_finite() && k.c.is_finite());
    }

    #[test]
    fn density_falls_back_to_uniform_when_aversion_zeroes_all_mass() {
        let space = Log2Space::new(100.0, 400.0, 12);
        let mut params = build_params(&space);
        params.set_roughness_aversion(ROUGHNESS_AVERSION_MAX);
        let mut landscape = Landscape::new(space);
        let n = landscape.acoustic.roughness01.len();
        landscape.acoustic.harmonicity = vec![0.6; n];
        landscape.acoustic.roughness01 = vec![1.0; n];
        landscape.recompute_consonance(&params);
        assert!(
            landscape
                .acoustic
                .consonance_density_mass
                .iter()
                .all(|&m| m == 0.0)
        );
        let total: f32 = landscape.acoustic.consonance_density.iter().sum();
        assert!((total - 1.0).abs() < 1e-5, "total={total}");
        assert!(
            landscape
                .acoustic
                .consonance_density
                .iter()
                .all(|p| p.is_finite() && *p > 0.0)
        );
    }

    #[test]
    fn consonance_field_level_independent_of_update_order() {
        let space = Log2Space::new(100.0, 400.0, 12);
        let params = build_params(&space);
        let mut a = Landscape::new(space.clone());
        let n = a.acoustic.roughness01.len();
        a.acoustic.harmonicity = vec![0.75; n];
        a.acoustic.roughness01 = vec![0.35; n];
        a.recompute_consonance(&params);
        let c_a = a.acoustic.consonance_field_level.clone();

        let mut b = Landscape::new(space);
        b.acoustic.roughness01 = vec![0.35; n];
        b.acoustic.harmonicity = vec![0.75; n];
        b.recompute_consonance(&params);
        for i in 0..n {
            assert!((c_a[i] - b.acoustic.consonance_field_level[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn consonance_field_score_decreases_with_roughness() {
        let space = Log2Space::new(100.0, 400.0, 12);
        let mut params = build_params(&space);
        params.consonance_kernel = ConsonanceKernel {
            a: 1.0,
            b: -1.0,
            c: 0.0,
            d: 0.0,
        };

        let mut landscape = Landscape::new(space);
        let n = landscape.acoustic.roughness01.len();
        landscape.acoustic.harmonicity = vec![1.0; n];
        landscape.acoustic.roughness = vec![0.0; n];

        landscape.acoustic.roughness01 = vec![0.0; n];
        landscape.recompute_consonance(&params);
        let c0 = landscape.acoustic.consonance_field_score[0];

        landscape.acoustic.roughness01 = vec![0.5; n];
        landscape.recompute_consonance(&params);
        let c1 = landscape.acoustic.consonance_field_score[0];

        landscape.acoustic.roughness01 = vec![1.0; n];
        landscape.recompute_consonance(&params);
        let c2 = landscape.acoustic.consonance_field_score[0];

        assert!(
            c0 > c1 && c1 > c2,
            "expected monotonic decrease: {c0} > {c1} > {c2}"
        );
    }

    #[test]
    fn density_definition_matches_rho_one_kernel() {
        let space = Log2Space::new(100.0, 400.0, 12);
        let params = build_params(&space);
        let mut landscape = Landscape::new(space);
        let n = landscape.acoustic.roughness01.len();
        landscape.acoustic.harmonicity = vec![0.5; n];
        landscape.acoustic.roughness01 = vec![0.2; n];
        landscape.recompute_consonance(&params);

        for i in 0..n {
            let h = landscape.acoustic.harmonicity01[i].clamp(0.0, 1.0);
            let r = landscape.acoustic.roughness01[i].clamp(0.0, 1.0);
            let expected = ConsonanceKernel::density_with_rho(1.0).score(h, r).max(0.0);
            let got = landscape.acoustic.consonance_density_mass[i];
            assert!(
                (got - expected).abs() < 1e-6,
                "density mass mismatch at i={i}: got={got} expected={expected}"
            );
            assert!(got.is_finite(), "density mass must be finite");
            assert!(
                (0.0..=1.0).contains(&got),
                "density mass out of [0,1]: {got}"
            );
        }
    }

    #[test]
    fn density_mass_edge_cases_match_definition() {
        let space = Log2Space::new(100.0, 400.0, 3);
        let params = build_params(&space);
        let mut landscape = Landscape::new(space);
        let n = landscape.acoustic.roughness01.len();
        landscape.acoustic.harmonicity = vec![0.0; n];
        landscape.acoustic.roughness01 = vec![0.4; n];
        landscape.acoustic.harmonicity[1] = 1.0;
        landscape.acoustic.roughness01[1] = 1.0;
        landscape.acoustic.harmonicity[2] = 1.0;
        landscape.acoustic.roughness01[2] = 0.0;
        landscape.recompute_consonance(&params);
        assert_eq!(landscape.acoustic.consonance_density_mass[0], 0.0); // H=0
        assert_eq!(landscape.acoustic.consonance_density_mass[1], 0.0); // R=1
        assert_eq!(landscape.acoustic.consonance_density_mass[2], 1.0); // H=1,R=0
    }

    #[test]
    fn density_mass_respects_rho_zero() {
        let space = Log2Space::new(100.0, 400.0, 12);
        let mut params = build_params(&space);
        params.consonance_density_roughness_gain = 0.0;
        let mut landscape = Landscape::new(space);
        let n = landscape.acoustic.roughness01.len();
        landscape.acoustic.harmonicity01 = vec![0.7; n];
        landscape.acoustic.roughness01 = vec![0.6; n];
        landscape.recompute_consonance(&params);

        for i in 0..n {
            let expected = landscape.acoustic.harmonicity01[i].clamp(0.0, 1.0);
            let got = landscape.acoustic.consonance_density_mass[i];
            assert!(
                (got - expected).abs() < 1e-6,
                "i={i} got={got} expected={expected}"
            );
        }
    }

    #[test]
    fn density_mass_respects_rho_two_with_clamp() {
        let space = Log2Space::new(100.0, 400.0, 12);
        let mut params = build_params(&space);
        params.consonance_density_roughness_gain = 2.0;
        let mut landscape = Landscape::new(space);
        let n = landscape.acoustic.roughness01.len();
        landscape.acoustic.harmonicity01 = vec![1.0; n];
        landscape.acoustic.roughness01 = vec![0.6; n];
        landscape.recompute_consonance(&params);

        for i in 0..n {
            let expected = (1.0 - 2.0 * 0.6f32).max(0.0);
            let got = landscape.acoustic.consonance_density_mass[i];
            assert!(
                (got - expected).abs() < 1e-6,
                "i={i} got={got} expected={expected}"
            );
        }
    }

    #[test]
    fn density_mass_sanitizes_non_finite_and_negative_rho() {
        let space = Log2Space::new(100.0, 400.0, 12);
        let mut params = build_params(&space);
        let mut landscape = Landscape::new(space);
        let n = landscape.acoustic.roughness01.len();
        landscape.acoustic.harmonicity01 = vec![0.8; n];
        landscape.acoustic.roughness01 = vec![0.25; n];

        params.consonance_density_roughness_gain = f32::NAN;
        landscape.recompute_consonance(&params);
        for &raw in &landscape.acoustic.consonance_density_mass {
            assert!(raw.is_finite());
            assert!(raw >= 0.0);
        }

        params.consonance_density_roughness_gain = -1.0;
        landscape.recompute_consonance(&params);
        for i in 0..n {
            let expected = landscape.acoustic.harmonicity01[i].clamp(0.0, 1.0);
            let got = landscape.acoustic.consonance_density_mass[i];
            assert!(
                (got - expected).abs() < 1e-6,
                "i={i} got={got} expected={expected}"
            );
        }
    }

    #[test]
    fn density_mass_stays_finite_for_extreme_positive_rho() {
        let space = Log2Space::new(100.0, 400.0, 12);
        let mut params = build_params(&space);
        params.consonance_density_roughness_gain = 1e30;
        let mut landscape = Landscape::new(space);
        let n = landscape.acoustic.roughness01.len();
        landscape.acoustic.harmonicity01 = vec![0.9; n];
        landscape.acoustic.roughness01 = vec![0.4; n];
        landscape.recompute_consonance(&params);

        for (i, &raw) in landscape
            .acoustic
            .consonance_density_mass
            .iter()
            .enumerate()
        {
            assert!(raw.is_finite(), "raw must be finite at i={i}");
            assert!(raw >= 0.0, "raw must be non-negative at i={i}: {raw}");
        }
    }

    #[test]
    fn density_normalization_and_fallbacks_work() {
        let space = Log2Space::new(100.0, 400.0, 12);
        let params = build_params(&space);
        let mut landscape = Landscape::new(space);
        let n = landscape.acoustic.roughness01.len();
        landscape.acoustic.harmonicity01 = vec![0.8; n];
        landscape.acoustic.roughness01 = vec![0.25; n];
        landscape.recompute_consonance(&params);

        let mut pmf = vec![0.0f32; n];
        let occupied_none = vec![false; n];
        landscape.build_consonance_density(&occupied_none, &mut pmf);
        let density_sum: f32 = pmf.iter().sum();
        assert!(
            (density_sum - 1.0).abs() < 1e-5,
            "consonance_density must sum to 1, got {density_sum}"
        );

        let mut occupied_some = vec![false; n];
        for i in (0..n).step_by(2) {
            occupied_some[i] = true;
        }
        landscape.build_consonance_density(&occupied_some, &mut pmf);
        let density_sum: f32 = pmf.iter().sum();
        assert!(
            (density_sum - 1.0).abs() < 1e-5,
            "sum with mask={density_sum}"
        );
        for i in 0..n {
            if occupied_some[i] {
                assert_eq!(pmf[i], 0.0, "occupied bin must be zero");
            }
        }

        landscape.acoustic.consonance_density_mass.fill(0.0);
        landscape.build_consonance_density(&occupied_none, &mut pmf);
        let density_sum: f32 = pmf.iter().sum();
        assert!(
            (density_sum - 1.0).abs() < 1e-5,
            "zero-raw fallback sum={density_sum}"
        );

        let occupied_all = vec![true; n];
        landscape.build_consonance_density(&occupied_all, &mut pmf);
        let density_sum: f32 = pmf.iter().sum();
        assert!(
            (density_sum - 1.0).abs() < 1e-5,
            "all-occupied fallback sum={density_sum}"
        );
    }

    #[test]
    #[should_panic]
    fn build_consonance_density_panics_on_len_mismatch() {
        let landscape = Landscape::new(Log2Space::new(100.0, 400.0, 12));
        let occupied = vec![false; landscape.acoustic.consonance_density_mass.len() - 1];
        let mut out = vec![0.0f32; landscape.acoustic.consonance_density_mass.len()];

        landscape.build_consonance_density(&occupied, &mut out);
    }

    #[test]
    fn recompute_consonance_sets_field_energy_consistently() {
        let space = Log2Space::new(100.0, 400.0, 12);
        let params = build_params(&space);
        let mut landscape = Landscape::new(space);
        let n = landscape.acoustic.roughness01.len();
        landscape.acoustic.harmonicity01 = vec![0.7; n];
        landscape.acoustic.roughness01 = vec![0.3; n];
        landscape.recompute_consonance(&params);
        for i in 0..n {
            let score = landscape.acoustic.consonance_field_score[i];
            let energy = landscape.acoustic.consonance_field_energy[i];
            assert!(
                (energy + score).abs() < 1e-6,
                "energy must be -score at i={i}: score={score} energy={energy}"
            );
        }
    }

    #[test]
    fn recompute_consonance_normalizes_density_pmf_from_raw() {
        let space = Log2Space::new(100.0, 400.0, 12);
        let params = build_params(&space);
        let mut landscape = Landscape::new(space);
        let n = landscape.acoustic.roughness01.len();
        landscape.acoustic.harmonicity = (0..n).map(|i| (i as f32 + 1.0) / n as f32).collect();
        landscape.acoustic.roughness01 = vec![0.25; n];
        landscape.recompute_consonance(&params);

        let sum_raw: f32 = landscape
            .acoustic
            .consonance_density_mass
            .iter()
            .map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 })
            .sum();
        assert!(sum_raw > 0.0 && sum_raw.is_finite());

        for i in 0..n {
            let expected = landscape.acoustic.consonance_density_mass[i].max(0.0) / sum_raw;
            let got = landscape.acoustic.consonance_density[i];
            assert!(
                (got - expected).abs() < 1e-6,
                "density pmf mismatch at i={i}: got={got} expected={expected}"
            );
        }

        let pmf_sum: f32 = landscape.acoustic.consonance_density.iter().sum();
        assert!((pmf_sum - 1.0).abs() < 1e-6, "pmf sum={pmf_sum}");
    }

    #[test]
    fn recompute_consonance_density_falls_back_to_uniform_on_all_zero_raw() {
        let space = Log2Space::new(100.0, 400.0, 12);
        let params = build_params(&space);
        let mut landscape = Landscape::new(space);
        let n = landscape.acoustic.roughness01.len();
        landscape.acoustic.harmonicity.fill(0.0);
        landscape.acoustic.roughness01.fill(1.0);
        landscape.recompute_consonance(&params);

        let uniform = 1.0 / n as f32;
        for (i, &p) in landscape.acoustic.consonance_density.iter().enumerate() {
            assert!((p - uniform).abs() < 1e-6, "i={i} p={p} uniform={uniform}");
        }
    }

    #[test]
    fn recompute_consonance_keeps_level_finite_and_bounded() {
        let space = Log2Space::new(100.0, 400.0, 12);
        let params = build_params(&space);
        let mut landscape = Landscape::new(space);
        let n = landscape.acoustic.roughness01.len();
        landscape.acoustic.harmonicity01 = vec![0.7; n];
        landscape.acoustic.roughness01 = vec![0.3; n];
        landscape.recompute_consonance(&params);

        for (i, &level) in landscape.acoustic.consonance_field_level.iter().enumerate() {
            assert!(level.is_finite(), "level must be finite at i={i}: {level}");
            assert!(
                (0.0..=1.0).contains(&level),
                "level must be within [0,1] at i={i}: {level}"
            );
        }
    }

    #[test]
    fn resize_to_space_keeps_lengths_and_allows_recompute() {
        let space_a = Log2Space::new(100.0, 400.0, 12);
        let space_b = Log2Space::new(80.0, 800.0, 24);
        let mut landscape = Landscape::new(space_a);
        landscape.acoustic.harmonicity.fill(0.6);
        landscape.acoustic.roughness01.fill(0.2);

        landscape.resize_to_space(space_b.clone());
        let n = space_b.n_bins();
        assert_eq!(landscape.acoustic.roughness.len(), n);
        assert_eq!(landscape.acoustic.roughness01.len(), n);
        assert_eq!(landscape.acoustic.harmonicity.len(), n);
        assert_eq!(landscape.acoustic.harmonicity01.len(), n);
        assert_eq!(landscape.acoustic.consonance_field_score.len(), n);
        assert_eq!(landscape.acoustic.consonance_field_level.len(), n);
        assert_eq!(landscape.acoustic.consonance_density_mass.len(), n);
        assert_eq!(landscape.acoustic.consonance_density.len(), n);
        assert_eq!(landscape.acoustic.consonance_field_energy.len(), n);
        assert_eq!(landscape.acoustic.consonance_field_score_eff.len(), n);
        assert_eq!(landscape.acoustic.consonance_field_level_eff.len(), n);
        assert_eq!(landscape.acoustic.consonance_density_mass_eff.len(), n);
        assert_eq!(landscape.acoustic.perc_habituation_state_scan.len(), n);
        assert_eq!(landscape.acoustic.subjective_intensity.len(), n);
        assert_eq!(landscape.acoustic.power_scan.len(), n);

        let params = build_params(&space_b);
        landscape.recompute_consonance(&params);
    }

    #[test]
    #[cfg(feature = "plotcheck")]
    fn plot_consonance_variants_scan_png() -> Result<(), Box<dyn std::error::Error>> {
        use plotters::prelude::*;

        // Shared x-axis tick label: the axis is log2(Hz), the label is Hz.
        fn hz_label(x_log2: &f32) -> String {
            format!("{:.0}", 2.0f32.powf(*x_log2))
        }

        std::fs::create_dir_all("target/plots")?;

        let space = Log2Space::new(20.0, 8000.0, 96);
        let mut params = build_params(&space);
        // Keep the E1 scan style kernel coefficients used in the paper tooling.
        params.consonance_kernel = ConsonanceKernel {
            a: 1.0,
            b: -0.85,
            c: 0.5,
            d: 0.0,
        };
        params.consonance_representation = ConsonanceRepresentationParams {
            beta: 2.0,
            theta: 0.0,
        };

        let n = space.n_bins();
        let anchor_hz = 440.0f32;
        let anchor_idx = space.index_of_freq(anchor_hz).unwrap_or(n / 2);
        let (_erb, du) = crate::core::roughness_kernel::erb_grid(&space);

        let mut env_scan = vec![0.0f32; n];
        env_scan[anchor_idx] = 1.0;
        let mut density_scan = vec![0.0f32; n];
        density_scan[anchor_idx] = 1.0 / du[anchor_idx].max(1e-12);

        let (h_pot_scan, _) = params
            .harmonicity_kernel
            .potential_h_from_log2_spectrum(&env_scan, &space);
        let (r_pot_scan, _) = params
            .roughness_kernel
            .potential_r_from_log2_spectrum_density(&density_scan, &space);

        let h_ref_max = h_pot_scan.iter().copied().fold(0.0f32, f32::max).max(1e-12);
        let mut h01_scan = vec![0.0f32; n];
        crate::core::psycho_state::h_pot_scan_to_h_state01_scan(
            &h_pot_scan,
            h_ref_max,
            &mut h01_scan,
        );

        let r_ref = crate::core::psycho_state::compute_roughness_reference(&params, &space);
        let mut r01_scan = vec![0.0f32; n];
        crate::core::psycho_state::r_pot_scan_to_r_state01_scan(
            &r_pot_scan,
            r_ref.peak,
            params.roughness_k,
            &mut r01_scan,
        );

        let mut c_score_scan = vec![0.0f32; n];
        let mut c_level_scan = vec![0.0f32; n];
        let mut c_density_mass_scan = vec![0.0f32; n];
        let mut c_energy_scan = vec![0.0f32; n];
        let density_kernel =
            ConsonanceKernel::density_with_rho(params.consonance_density_roughness_gain);
        for i in 0..n {
            let h = h01_scan[i].clamp(0.0, 1.0);
            let r = r01_scan[i].clamp(0.0, 1.0);
            let score = params.consonance_kernel.score(h01_scan[i], r01_scan[i]);
            c_score_scan[i] = score;
            c_level_scan[i] = params.consonance_representation.level(score);
            c_density_mass_scan[i] = density_kernel.score(h, r).max(0.0);
            c_energy_scan[i] = params.consonance_representation.energy(score);
        }
        let sum_raw: f32 = c_density_mass_scan.iter().sum();
        let mut c_density_scan = vec![0.0f32; n];
        if sum_raw > 0.0 && sum_raw.is_finite() {
            for i in 0..n {
                c_density_scan[i] = c_density_mass_scan[i] / sum_raw;
            }
        } else {
            let uniform = 1.0 / n as f32;
            c_density_scan.fill(uniform);
        }

        let density_sum: f32 = c_density_scan.iter().sum();
        assert!(
            (density_sum - 1.0).abs() < 1e-5,
            "density sum={density_sum}"
        );

        for i in 0..n {
            let score = c_score_scan[i];
            let level = c_level_scan[i];
            let density_mass = c_density_mass_scan[i];
            let density = c_density_scan[i];
            let energy = c_energy_scan[i];
            assert!(score.is_finite(), "score not finite at {i}");
            assert!(level.is_finite(), "level not finite at {i}");
            assert!(density_mass.is_finite(), "density mass not finite at {i}");
            assert!(density.is_finite(), "density not finite at {i}");
            assert!(energy.is_finite(), "energy not finite at {i}");
            assert!(
                (energy + score).abs() < 1e-6,
                "energy must be -score at i={i}: score={score} energy={energy}"
            );
            assert!((0.0..=1.0).contains(&level), "level out of range at {i}");
            assert!(density_mass >= 0.0, "density mass negative at {i}");
            assert!(density >= 0.0, "density negative at {i}");
        }

        let csv_path = "target/plots/it_consonance_e1_stack.csv";
        let mut csv = String::from(
            "freq_hz,h01,r01,c_field_score,c_field_level,c_density_mass,c_density_pmf,c_field_energy\n",
        );
        for i in 0..n {
            csv.push_str(&format!(
                "{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}\n",
                space.centers_hz[i],
                h01_scan[i],
                r01_scan[i],
                c_score_scan[i],
                c_level_scan[i],
                c_density_mass_scan[i],
                c_density_scan[i],
                c_energy_scan[i],
            ));
        }
        std::fs::write(csv_path, csv)?;

        let png_path = "target/plots/it_consonance_e1_stack.png";
        let root = BitMapBackend::new(png_path, (1600, 2100)).into_drawing_area();
        root.fill(&WHITE)?;
        let areas = root.split_evenly((7, 1));

        let x_min_hz = 20.0f32;
        let x_max_hz = 8000.0f32;
        let x_min = x_min_hz.log2();
        let x_max = x_max_hz.log2();
        let x_log2_scan: Vec<f32> = space
            .centers_hz
            .iter()
            .copied()
            .map(|hz| hz.clamp(x_min_hz, x_max_hz).log2())
            .collect();

        let mut chart_h = ChartBuilder::on(&areas[0])
            .caption("E1-like Stack: H01", ("sans-serif", 20))
            .margin(10)
            .x_label_area_size(35)
            .y_label_area_size(75)
            .build_cartesian_2d(x_min..x_max, 0.0f32..1.0f32)?;
        chart_h
            .configure_mesh()
            .x_desc("frequency (Hz, log2 axis)")
            .x_label_formatter(&hz_label)
            .y_desc("H01")
            .draw()?;
        chart_h.draw_series(LineSeries::new(
            x_log2_scan.iter().copied().zip(h01_scan.iter().copied()),
            &GREEN,
        ))?;

        let mut chart_r = ChartBuilder::on(&areas[1])
            .caption("E1-like Stack: R01", ("sans-serif", 20))
            .margin(10)
            .x_label_area_size(35)
            .y_label_area_size(75)
            .build_cartesian_2d(x_min..x_max, 0.0f32..1.0f32)?;
        chart_r
            .configure_mesh()
            .x_desc("frequency (Hz, log2 axis)")
            .x_label_formatter(&hz_label)
            .y_desc("R01")
            .draw()?;
        chart_r.draw_series(LineSeries::new(
            x_log2_scan.iter().copied().zip(r01_scan.iter().copied()),
            &RED,
        ))?;

        let c_score_min = c_score_scan.iter().copied().fold(f32::INFINITY, f32::min);
        let c_score_max = c_score_scan
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let c_score_pad = ((c_score_max - c_score_min).abs() * 0.1).max(1e-3);
        let mut chart_score = ChartBuilder::on(&areas[2])
            .caption("E1-like Stack: C_field_score", ("sans-serif", 20))
            .margin(10)
            .x_label_area_size(35)
            .y_label_area_size(75)
            .build_cartesian_2d(
                x_min..x_max,
                (c_score_min - c_score_pad)..(c_score_max + c_score_pad),
            )?;
        chart_score
            .configure_mesh()
            .x_desc("frequency (Hz, log2 axis)")
            .x_label_formatter(&hz_label)
            .y_desc("score")
            .draw()?;
        chart_score.draw_series(LineSeries::new(
            x_log2_scan
                .iter()
                .copied()
                .zip(c_score_scan.iter().copied()),
            &BLUE,
        ))?;

        let mut chart_level = ChartBuilder::on(&areas[3])
            .caption("E1-like Stack: C_field_level", ("sans-serif", 20))
            .margin(10)
            .x_label_area_size(35)
            .y_label_area_size(75)
            .build_cartesian_2d(x_min..x_max, 0.0f32..1.0f32)?;
        chart_level
            .configure_mesh()
            .x_desc("frequency (Hz, log2 axis)")
            .x_label_formatter(&hz_label)
            .y_desc("level")
            .draw()?;
        chart_level.draw_series(LineSeries::new(
            x_log2_scan
                .iter()
                .copied()
                .zip(c_level_scan.iter().copied()),
            &MAGENTA,
        ))?;

        let c_weight_max = c_density_mass_scan
            .iter()
            .copied()
            .fold(0.0f32, f32::max)
            .max(1e-12);
        let mut chart_weight = ChartBuilder::on(&areas[4])
            .caption("E1-like Stack: C_density_mass", ("sans-serif", 20))
            .margin(10)
            .x_label_area_size(35)
            .y_label_area_size(75)
            .build_cartesian_2d(x_min..x_max, 0.0f32..(c_weight_max * 1.05))?;
        chart_weight
            .configure_mesh()
            .x_desc("frequency (Hz, log2 axis)")
            .x_label_formatter(&hz_label)
            .y_desc("density weight raw")
            .draw()?;
        chart_weight.draw_series(LineSeries::new(
            x_log2_scan
                .iter()
                .copied()
                .zip(c_density_mass_scan.iter().copied()),
            &CYAN,
        ))?;

        let c_density_max = c_density_scan
            .iter()
            .copied()
            .fold(0.0f32, f32::max)
            .max(1e-12);
        let mut chart_density = ChartBuilder::on(&areas[5])
            .caption("E1-like Stack: C_density_pmf", ("sans-serif", 20))
            .margin(10)
            .x_label_area_size(35)
            .y_label_area_size(75)
            .build_cartesian_2d(x_min..x_max, 0.0f32..(c_density_max * 1.05))?;
        chart_density
            .configure_mesh()
            .x_desc("frequency (Hz, log2 axis)")
            .x_label_formatter(&hz_label)
            .y_desc("density pmf")
            .draw()?;
        chart_density.draw_series(LineSeries::new(
            x_log2_scan
                .iter()
                .copied()
                .zip(c_density_scan.iter().copied()),
            &BLACK,
        ))?;

        let c_energy_min = c_energy_scan.iter().copied().fold(f32::INFINITY, f32::min);
        let c_energy_max = c_energy_scan
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let c_energy_pad = ((c_energy_max - c_energy_min).abs() * 0.1).max(1e-3);
        let mut chart_energy = ChartBuilder::on(&areas[6])
            .caption("E1-like Stack: C_field_energy", ("sans-serif", 20))
            .margin(10)
            .x_label_area_size(35)
            .y_label_area_size(75)
            .build_cartesian_2d(
                x_min..x_max,
                (c_energy_min - c_energy_pad)..(c_energy_max + c_energy_pad),
            )?;
        chart_energy
            .configure_mesh()
            .x_desc("frequency (Hz, log2 axis)")
            .x_label_formatter(&hz_label)
            .y_desc("energy")
            .draw()?;
        chart_energy.draw_series(LineSeries::new(
            x_log2_scan
                .iter()
                .copied()
                .zip(c_energy_scan.iter().copied()),
            &BLUE,
        ))?;

        root.present()?;
        assert!(std::path::Path::new(png_path).exists());
        assert!(std::path::Path::new(csv_path).exists());
        Ok(())
    }
}
