pub(crate) use super::synchronous::AnalysisGeometry;
use super::synchronous::SynchronousAnalysis;
use crate::core::auditory_frontend::PowerObserver;
use crate::core::landscape::{Landscape, LandscapeParams, LandscapeUpdate};

/// Spectral analysis shared with the body's synchronous perception path.
#[derive(Clone)]
pub struct AnalysisStream {
    spectral_history: bool,
    support_history_planned: bool,
    support_display_planned: bool,
    /// No valuation or history consumer can read support; GUI frames finish it.
    support_display_only: bool,
    analysis: SynchronousAnalysis,
    params: LandscapeParams,
    onset_habituation: Option<crate::core::onset_habituation::OnsetHabituation>,
    next_sample: u64,
    support_buffers: Option<[std::sync::Arc<crate::core::harmonic_support::Snapshot>; 2]>,
    support_next: usize,
    #[cfg(feature = "research")]
    research: ResearchAnalysisStream,
}

#[cfg(feature = "research")]
#[derive(Clone, Default)]
struct ResearchAnalysisStream {
    tonal_context: Option<crate::core::tonal_context::Context>,
    pitch_set: Option<crate::core::tonal_context::pitch_set::Tracker>,
}

impl AnalysisStream {
    #[cfg(test)]
    pub(crate) fn aud_m1_shadow_diagnostic(&self) -> serde_json::Value {
        self.analysis.frontend.diagnostic()
    }

    pub(crate) fn new(params: LandscapeParams, geometry: AnalysisGeometry) -> Self {
        let mut analysis = SynchronousAnalysis::new(geometry, &params);
        // Live analysis publishes raw perception; the worker derives consonance.
        let ref_peak = analysis.landscape.acoustic.roughness_ref_peak;
        analysis.landscape = Landscape::new(analysis.landscape.acoustic.space.clone());
        analysis.landscape.set_analysis_metadata(
            params.roughness_kernel.params,
            params.harmonicity_kernel.params,
            params.consonance_field_kernel(),
            params.roughness_k,
            ref_peak,
            params.roughness_ref_eps,
        );
        Self {
            spectral_history: true,
            support_history_planned: false,
            support_display_planned: false,
            support_display_only: false,
            analysis,
            params,
            onset_habituation: None,
            next_sample: 0,
            support_buffers: None,
            support_next: 0,
            #[cfg(feature = "research")]
            research: Default::default(),
        }
    }

    pub(crate) fn enable_support(
        &mut self,
        geometry: std::sync::Arc<crate::core::harmonic_support::Geometry>,
        retain_history: bool,
    ) {
        self.support_history_planned |= retain_history;
        self.analysis.potentials.support_active = true;
        self.analysis.potentials.support_roots =
            Some(vec![
                0.;
                self.params.harmonicity_kernel.root_buffer_len(
                    &self.analysis.landscape.acoustic.space
                )
            ]);
        self.support_buffers = Some(std::array::from_fn(|_| {
            std::sync::Arc::new(crate::core::harmonic_support::Snapshot::new(
                geometry.clone(),
            ))
        }));
    }

    /// `only` is set when the scene can never activate support weights or history.
    pub(crate) fn publish_support_for_display(&mut self, only: bool) {
        self.support_display_planned = true;
        self.support_display_only = only;
    }

    pub(crate) fn enable_onset_habituation(&mut self, period: f64) {
        let mut state = crate::core::onset_habituation::OnsetHabituation::new(
            &self.analysis.landscape.acoustic.space,
            self.analysis.frontend.band_energy().0,
            self.params.habituation,
            period,
            self.params.fs,
        );
        state.settling_samples = self.analysis.frontend.band_settling_samples();
        self.onset_habituation = Some(state);
        self.analysis
            .landscape
            .acoustic
            .onset_habituation_state_scan =
            vec![0.0; self.analysis.landscape.acoustic.space.n_bins()].into();
    }

    #[cfg(not(feature = "research"))]
    #[inline(always)]
    fn reset_spectral_analysis(&mut self) {
        self.analysis.reset(&self.params);
    }

    pub(crate) fn gap_to(&mut self, sample: u64) {
        let window = self.window_samples();
        let hop = self.hop_samples();
        if let Some(state) = &mut self.onset_habituation {
            state.missing(sample.saturating_sub(self.next_sample));
            state.restart_frontend(window, self.analysis.frontend.band_hop_counts(), hop);
        }
        #[cfg(feature = "research")]
        {
            if let Some(state) = &mut self.research.tonal_context {
                state.invalidate();
            }
            if let Some(state) = &mut self.research.pitch_set {
                state.gap(sample);
            }
        }
        self.reset_spectral_analysis();
        self.next_sample = sample;
        #[cfg(feature = "research")]
        {
            self.analysis.landscape.ecology.research.pitch_set =
                self.research.pitch_set.as_ref().and_then(|s| s.snapshot());
        }
        self.analysis.landscape.acoustic.onset_habituation_known = false;
    }

    /// The physical power scan for Flora resources, once a full window has been heard.
    pub(crate) fn resource_power(&self) -> Option<&[f32]> {
        self.analysis.power()
    }

    /// Publish `acoustic.power_scan` for reported spectral history, taps and Flora resources.
    pub(crate) fn with_power(mut self, enabled: bool) -> Self {
        self.analysis.power_enabled = enabled;
        self
    }

    pub(crate) fn power_enabled(&self) -> bool {
        self.analysis.power_enabled
    }

    /// Only a report that asks for spectral history reads it; it summarizes the power scan.
    pub(crate) fn with_spectral_history(mut self, enabled: bool) -> Self {
        self.spectral_history = enabled;
        self
    }

    pub(crate) fn spectral_history_enabled(&self) -> bool {
        self.spectral_history && self.power_enabled()
    }

    /// `onset_history` copies the mixed attack detector, with its pre-birth state, so the
    /// observer publishes the attack history of everything except its own PCM.
    pub(crate) fn voice_observer(&self, onset_history: bool) -> Self {
        let mut observer = Self {
            spectral_history: false,
            support_history_planned: self.support_history_planned,
            support_display_planned: false,
            support_display_only: false,
            analysis: self.analysis.clone(),
            params: self.params.clone(),
            onset_habituation: self
                .onset_habituation
                .as_ref()
                .filter(|_| onset_history)
                .cloned(),
            next_sample: self.next_sample,
            support_buffers: self.support_buffers.as_ref().map(|buffers| {
                std::array::from_fn(|_| {
                    std::sync::Arc::new(crate::core::harmonic_support::Snapshot::new(
                        buffers[0].geometry.clone(),
                    ))
                })
            }),
            support_next: 0,
            #[cfg(feature = "research")]
            research: Default::default(),
        };
        // Display-only support belongs to the mixed habitat, not LOO consumers.
        if self.support_display_planned {
            let valued = observer.analysis.landscape.harmonic.support_valued();
            observer.analysis.potentials.support_active =
                observer.support_buffers.is_some() && (valued || observer.support_history_planned);
            if !observer.analysis.potentials.support_active {
                observer.analysis.landscape.harmonic.support = None;
            }
        }
        if observer.onset_habituation.is_none() {
            let acoustic = &mut observer.analysis.landscape.acoustic;
            acoustic.onset_habituation_state_scan = std::sync::Arc::from([]);
            acoustic.onset_habituation_end = 0;
            acoustic.onset_habituation_known = false;
        }
        // Voice observers consume H/R only, even when the mixed stream feeds Flora.
        observer.analysis.power_enabled = false;
        observer
    }

    /// Whether a `voice_observer` of this stream publishes harmonic support.
    pub(crate) fn observer_support_active(&self) -> bool {
        if self.support_display_planned {
            let valued = self.analysis.landscape.harmonic.support_valued();
            self.support_buffers.is_some() && (valued || self.support_history_planned)
        } else {
            self.analysis.potentials.support_active
        }
    }

    pub(crate) fn has_onset_history(&self) -> bool {
        self.onset_habituation.is_some()
    }

    /// Whether an observer that has heard exactly this stream's input can read
    /// `request`'s observation here: this stream computes, and finishes, every part.
    pub(crate) fn serves_observer(&self, request: &super::loo::ObservationRequest) -> bool {
        (!request.resource_power || self.analysis.power_enabled)
            && !(request.hr && self.support_display_only && self.observer_support_active())
    }

    /// `retain_site_components(plan)` drops attack history that an observer sharing this
    /// stream may still carry.
    pub(crate) fn drops_onset_history(&self, plan: &super::loo::SitePcm) -> bool {
        !plan.onset && self.onset_habituation.is_some()
    }

    pub(crate) fn site_observer(&self, f: &super::loo::SitePcm) -> Self {
        let mut stream = self.voice_observer(f.onset);
        stream.analysis.power_enabled = f.resource_power;
        #[cfg(feature = "research")]
        {
            if f.tonal {
                stream.research.tonal_context = self.new_tonal_observer(true);
            }
            stream.analysis.landscape.ecology.research.pitch_set_weight = 0.;
            stream.analysis.landscape.ecology.research.pitch_set = None;
        }
        stream
    }

    pub(crate) fn retain_site_components(&mut self, plan: &super::loo::SitePcm) {
        if !plan.resource_power {
            self.analysis.power_enabled = false;
        }
        if !plan.onset && self.onset_habituation.take().is_some() {
            self.analysis
                .landscape
                .acoustic
                .onset_habituation_state_scan = std::sync::Arc::from([]);
            self.analysis.landscape.acoustic.onset_habituation_known = false;
        }
        #[cfg(feature = "research")]
        if !plan.tonal {
            {
                self.research.tonal_context = None;
            }
        }
    }

    pub(crate) fn resource_observer(&self) -> PowerObserver {
        self.analysis.frontend.power_observer()
    }

    #[cfg(all(test, feature = "native", feature = "loo-diagnostic"))]
    pub(crate) fn oracle_attacks(&self) -> impl Iterator<Item = usize> + '_ {
        self.onset_habituation
            .as_ref()
            .unwrap()
            .attacks_at(self.next_sample)
    }

    #[cfg(all(test, feature = "native", feature = "loo-diagnostic"))]
    pub(crate) fn oracle_own(&mut self, own: &[f32], guard: bool) {
        self.analysis.frontend.oracle_own(own, guard);
    }

    pub fn last(&self) -> &Landscape {
        &self.analysis.landscape
    }
    pub(crate) fn window_samples(&self) -> usize {
        self.analysis.window
    }
    pub(crate) fn hop_samples(&self) -> usize {
        self.analysis.hop
    }
    pub(crate) fn sample_rate(&self) -> f32 {
        self.params.fs
    }

    /// Process one complete hop, or hold state on empty input.
    /// Callers clone the borrowed frame only when publishing it.
    pub fn process(&mut self, audio: &[f32]) -> &Landscape {
        self.process_from(audio, None)
    }

    /// Continue independently from `source`'s front-end state, taken before either
    /// stream processes the first differing hop.
    #[cfg(any(test, not(feature = "native")))]
    pub(crate) fn adopt_frontend(&mut self, source: &AnalysisStream) {
        self.analysis.frontend = source.analysis.frontend.clone();
    }

    /// With a `source` that has just processed bit-identical PCM, reuse its perception.
    /// Valid only while both front ends saw the same history and this stream publishes no
    /// power scan; see `adopt_frontend`.
    pub(crate) fn process_from(
        &mut self,
        audio: &[f32],
        source: Option<&AnalysisStream>,
    ) -> &Landscape {
        debug_assert!(source.is_none() || !self.analysis.power_enabled);
        if !audio.is_empty() {
            assert_eq!(audio.len(), self.hop_samples(), "one complete analysis hop");
            #[cfg(feature = "research")]
            if self.research.pitch_set.is_none()
                && let Some(state) = &mut self.research.tonal_context
            {
                state.process(audio);
            }
            match source {
                Some(source) => self.analysis.copy_spectral(&source.analysis, &self.params),
                None => self.analysis.process_spectral(audio, 1, &self.params, true),
            }
            #[cfg(feature = "research")]
            if let Some(ps) = &mut self.research.pitch_set {
                let mass = self.analysis.landscape.acoustic.loudness_mass;
                let gate = mass.is_finite() && mass > self.params.roughness_ref_eps.max(1e-12);
                if let Some(tc) = &mut self.research.tonal_context {
                    tc.process_with_pitch_set(audio, self.next_sample, gate, ps);
                } else {
                    ps.process_standalone(audio, self.next_sample, gate);
                }
                {
                    self.analysis.landscape.ecology.research.pitch_set = ps.snapshot();
                }
            }
            self.next_sample = self.next_sample.saturating_add(audio.len() as u64);
            if self.analysis.potentials.support_active
                && let Some(buffers) = &mut self.support_buffers
            {
                self.analysis.landscape.harmonic.support = None;
                let snapshot = std::sync::Arc::make_mut(&mut buffers[self.support_next]);
                let observe = if self.support_display_only {
                    crate::core::harmonic_support::Snapshot::defer_projection
                } else {
                    crate::core::harmonic_support::Snapshot::observe_projection
                };
                observe(
                    snapshot,
                    &self.analysis.landscape.acoustic.subjective_intensity,
                    self.analysis.potentials.support_roots.as_deref(),
                    self.params.roughness_ref_eps,
                    self.next_sample,
                );
                self.analysis.landscape.harmonic.support = Some(buffers[self.support_next].clone());
                self.support_next ^= 1;
            }
            if let Some(state) = &mut self.onset_habituation {
                state.process(
                    self.analysis.frontend.band_energy().1,
                    audio.len(),
                    self.next_sample,
                );
                let frame = &mut self.analysis.landscape;
                if frame.acoustic.onset_habituation_state_scan.len() != state.state.len() {
                    frame.acoustic.onset_habituation_state_scan = state.state.clone().into();
                } else {
                    std::sync::Arc::make_mut(&mut frame.acoustic.onset_habituation_state_scan)
                        .copy_from_slice(&state.state);
                }
                frame.acoustic.onset_habituation_end = self.next_sample;
                frame.acoustic.onset_habituation_known = state.known();
            }
        }
        &self.analysis.landscape
    }

    pub fn reset(&mut self) {
        let window = self.window_samples();
        let hop = self.hop_samples();
        if let Some(state) = &mut self.onset_habituation {
            state.reset();
            state.restart_frontend(window, self.analysis.frontend.band_hop_counts(), hop);
        }
        #[cfg(feature = "research")]
        if let Some(state) = &mut self.research.tonal_context {
            state.invalidate();
        }
        self.reset_spectral_analysis();
        self.next_sample = 0;
        #[cfg(feature = "research")]
        if self.research.pitch_set.is_some() {
            self.enable_pitch_set(self.analysis.landscape.ecology.research.pitch_set_weight);
        }
        self.analysis.landscape.acoustic.onset_habituation_known = false;
    }

    pub fn apply_update(&mut self, upd: LandscapeUpdate) {
        #[cfg(feature = "research")]
        {
            if let Some(weight) = upd.research.harmonic_relations_weight
                && weight.is_finite()
                && (-1. ..=1.).contains(&weight)
            {
                self.analysis.landscape.harmonic.research.relations_weight = weight;
                self.support_history_planned |= weight != 0.;
            }
            if let Some(weight) = upd.research.harmonic_continuation_weight
                && weight.is_finite()
                && (-1. ..=1.).contains(&weight)
            {
                self.analysis
                    .landscape
                    .harmonic
                    .research
                    .continuation_weight = weight;
                self.support_history_planned |= weight != 0.;
            }
            for (axis, value) in upd.research.support_preference.into_iter().enumerate() {
                if let Some(value) = value {
                    self.analysis
                        .landscape
                        .harmonic
                        .research
                        .support_weights
                        .set(axis, value);
                    self.analysis.potentials.support_active = self.support_buffers.is_some()
                        && (self
                            .analysis
                            .landscape
                            .harmonic
                            .research
                            .support_weights
                            .active()
                            || self.support_history_planned
                            || self.support_display_planned);
                    if !self.analysis.potentials.support_active {
                        self.analysis.landscape.harmonic.support = None;
                    }
                }
            }
            if upd.research.harmonic_relations_weight.is_some()
                || upd.research.harmonic_continuation_weight.is_some()
            {
                self.analysis.potentials.support_active = self.support_buffers.is_some()
                    && (self
                        .analysis
                        .landscape
                        .harmonic
                        .research
                        .support_weights
                        .active()
                        || self.support_history_planned
                        || self.support_display_planned);
                if !self.analysis.potentials.support_active {
                    self.analysis.landscape.harmonic.support = None;
                }
            }
        }
        if let Some(w) = upd.roughness_aversion {
            self.params.set_roughness_aversion(w);
        }
        if let Some(w) = upd.harmonicity_preference {
            self.params.set_harmonicity_preference(w);
        }
        if let Some(mode) = upd.pitch_objective_mode {
            self.analysis.landscape.pitch_objective_mode = mode;
        }
    }
}

#[cfg(feature = "research")]
impl AnalysisStream {
    fn reset_spectral_analysis(&mut self) {
        let pitch_set_weight = self.analysis.landscape.ecology.research.pitch_set_weight;
        let support_weights = self.analysis.landscape.harmonic.research.support_weights;
        self.analysis.reset(&self.params);
        self.analysis.landscape.harmonic.research.support_weights = support_weights;
        self.analysis.landscape.ecology.research.pitch_set_weight = pitch_set_weight;
    }

    pub(crate) fn enable_tonal_context(
        &mut self,
        decoder: std::sync::Arc<crate::core::tonal_context::Decoder>,
    ) {
        {
            self.research.tonal_context = Some(crate::core::tonal_context::Context::new(
                decoder,
                self.next_sample,
            ));
        }
    }

    pub(crate) fn enable_pitch_set(&mut self, weight: f64) {
        assert_eq!(self.params.fs, 48000.);
        {
            self.analysis.landscape.ecology.research.pitch_set_weight = weight;
        }
        {
            self.research.pitch_set = Some(crate::core::tonal_context::pitch_set::Tracker::new(
                self.research
                    .tonal_context
                    .as_ref()
                    .is_some_and(|s| s.valid()),
                self.hop_samples(),
                self.window_samples(),
                self.next_sample,
            ));
        }
    }

    pub(crate) fn tonal_snapshot(
        &self,
    ) -> Option<std::sync::Arc<crate::core::tonal_context::Snapshot>> {
        self.research
            .tonal_context
            .as_ref()
            .and_then(|s| s.snapshot())
    }

    pub(crate) fn new_tonal_observer(
        &self,
        birth: bool,
    ) -> Option<crate::core::tonal_context::Context> {
        {
            self.research.tonal_context.as_ref().map(|s| {
                if birth {
                    s.clone()
                } else {
                    s.fresh(self.next_sample)
                }
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "research")]
    #[test]
    fn pitch_set_scene_reset_restarts_without_reviving_tc() {
        let (geometry, params) = crate::runtime::body_metabolism_test_core();
        let mut stream = AnalysisStream::new(params, geometry).with_power(false);
        stream.enable_tonal_context(crate::core::tonal_context::Decoder::unqueried_for_test());
        stream.enable_pitch_set(1.);
        let site = stream.site_observer(&super::super::loo::SitePcm {
            id: 1,
            site_energy_and_metabolism: true,
            resource_power: true,
            onset: true,
            tonal: true,
            samples: vec![0.; 512],
        });
        assert!(
            site.research.pitch_set.is_none()
                && site.voice_observer(true).research.pitch_set.is_none()
        );
        let pcm: Vec<_> = (0..51200)
            .map(|n| (0.1 * (std::f64::consts::TAU * 220. * n as f64 / 48000.).sin()) as f32)
            .collect();
        for hop in pcm.chunks(512) {
            stream.process(hop);
        }
        let before = stream.last().ecology.research.pitch_set.clone().unwrap();
        assert!(stream.tonal_snapshot().is_some());
        stream.reset();
        assert!(stream.last().ecology.research.pitch_set.is_none());
        for hop in pcm.chunks(512) {
            stream.process(hop);
        }
        let after = stream.last().ecology.research.pitch_set.as_ref().unwrap();
        assert_eq!(before.exposure, after.exposure);
        assert!(stream.tonal_snapshot().is_none());
    }

    #[test]
    fn onset_habituation_has_one_optional_owner_and_reset_invalidates_publication() {
        let (geometry, params) = crate::runtime::body_metabolism_test_core();
        let mut stream = AnalysisStream::new(params, geometry).with_power(false);
        assert!(stream.onset_habituation.is_none());
        assert!(
            stream
                .last()
                .acoustic
                .onset_habituation_state_scan
                .is_empty()
        );
        stream.enable_onset_habituation(0.5);
        let silence = vec![0.0; stream.hop_samples()];
        assert!(!stream.last().acoustic.onset_habituation_known);
        stream.process(&silence);
        assert!(stream.last().acoustic.onset_habituation_known);
        let observer = stream.voice_observer(false);
        assert!(observer.onset_habituation.is_none());
        assert!(
            observer
                .last()
                .acoustic
                .onset_habituation_state_scan
                .is_empty()
        );
        assert!(!observer.last().acoustic.onset_habituation_known);
        stream.reset();
        assert!(!stream.last().acoustic.onset_habituation_known);
        assert!(
            stream
                .onset_habituation
                .as_ref()
                .unwrap()
                .state
                .iter()
                .all(|&x| x == 0.0)
        );
        stream.process(&silence);
        assert!(!stream.last().acoustic.onset_habituation_known);
    }

    #[test]
    fn disabling_power_preserves_perception() {
        let (geometry, params) = crate::runtime::body_metabolism_test_core();
        let mut enabled = AnalysisStream::new(params.clone(), geometry.clone());
        let mut disabled = AnalysisStream::new(params.clone(), geometry).with_power(false);
        for frame in 0..80 {
            let audio: Vec<_> = (0..enabled.hop_samples())
                .map(|n| {
                    let t = (frame * enabled.hop_samples() + n) as f32 / params.fs;
                    if (8..64).contains(&frame) {
                        0.1 * (std::f32::consts::TAU * 110.0 * t).cos()
                            + 0.07 * (std::f32::consts::TAU * 150.0 * t).sin()
                    } else {
                        0.0
                    }
                })
                .collect();
            let mut expected = enabled.process(&audio).clone();
            let mut actual = disabled.process(&audio).clone();
            expected.recompute_consonance(&params);
            actual.recompute_consonance(&params);
            for (a, b) in [
                (
                    &actual.acoustic.subjective_intensity,
                    &expected.acoustic.subjective_intensity,
                ),
                (&actual.acoustic.harmonicity, &expected.acoustic.harmonicity),
                (&actual.acoustic.roughness, &expected.acoustic.roughness),
                (&actual.acoustic.roughness01, &expected.acoustic.roughness01),
                (
                    &actual.acoustic.consonance_field_score,
                    &expected.acoustic.consonance_field_score,
                ),
                (
                    &actual.acoustic.consonance_density_mass,
                    &expected.acoustic.consonance_density_mass,
                ),
            ] {
                assert!(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
            assert!(actual.acoustic.power_scan.iter().all(|&p| p == 0.0));
            if (9..64).contains(&frame) {
                assert!(expected.acoustic.power_scan.iter().any(|&p| p > 0.0));
            }
            assert_eq!(
                crate::life::community::Community::aud_m1_respawn(&actual),
                crate::life::community::Community::aud_m1_respawn(&expected)
            );
            for range in [(55.0, 8000.0), (110.0, 880.0), (440.0, 3520.0)] {
                assert_eq!(
                    crate::life::community::Community::aud_m1_range_mass(&actual, range),
                    crate::life::community::Community::aud_m1_range_mass(&expected, range)
                );
            }
            let anchors = [110.0_f32.log2(), 150.0_f32.log2(), 220.0_f32.log2()];
            for &a in &anchors {
                let (chosen, _) =
                    crate::life::voice::pitch_core::aud_m1_hill_choice(&actual, a, &anchors);
                let (reference, _) =
                    crate::life::voice::pitch_core::aud_m1_hill_choice(&expected, a, &anchors);
                assert_eq!(chosen.to_bits(), reference.to_bits());
            }
        }
    }

    #[test]
    fn voice_observers_drop_resource_work_without_changing_perception() {
        let (geometry, params) = crate::runtime::body_metabolism_test_core();
        let support = crate::core::harmonic_support::Geometry::new(
            &geometry.space,
            &params.harmonicity_kernel,
        );
        let mut mixed = AnalysisStream::new(params, geometry);
        mixed.enable_support(support, false);
        let audio: Vec<_> = (0..mixed.hop_samples())
            .map(|i| 0.03 * (i as f32 * 0.11).sin())
            .collect();
        for _ in 0..40 {
            mixed.process(&audio);
        }
        assert!(mixed.resource_power().is_some());
        let mut voice = mixed.voice_observer(false);
        assert!(voice.resource_power().is_none());
        let retained_power = voice.last().acoustic.power_scan.clone();
        for _ in 0..40 {
            assert!(!voice.analysis.power_enabled);
            let expected = mixed.process(&audio);
            let actual = voice.process(&audio);
            assert_eq!(actual.acoustic.power_scan, retained_power);
            assert_eq!(actual.acoustic.harmonicity, expected.acoustic.harmonicity);
            assert_eq!(actual.acoustic.roughness01, expected.acoustic.roughness01);
            assert_eq!(
                actual.harmonic.support.as_ref().unwrap().focus,
                expected.harmonic.support.as_ref().unwrap().focus
            );
        }
    }

    #[test]
    fn harmonicity_preference_live_update_reaches_analysis_and_loo_without_changing_sensation() {
        use crate::core::stream::loo::Observer;
        let (geometry, params) = crate::runtime::body_metabolism_test_core();
        let mut original = AnalysisStream::new(params.clone(), geometry).with_power(false);
        let audio: Vec<_> = (0..original.hop_samples())
            .map(|i| 0.03 * (i as f32 * 0.11).sin())
            .collect();
        for _ in 0..4 {
            original.process(&audio);
        }
        let mut updated = original.clone();
        let mut observer = Observer::new(
            crate::core::stream::loo::test_support::voice(7, 0),
            crate::core::stream::loo::test_support::voice_request(false),
            &original,
        );
        let update = LandscapeUpdate {
            harmonicity_preference: Some(0.0),
            ..Default::default()
        };
        updated.apply_update(update);
        observer.update(update);
        let mut changed_params = params.clone();
        changed_params.set_harmonicity_preference(0.0);
        for _ in 0..4 {
            let mut reference = original.process(&audio).clone();
            let mut actual = updated.process(&audio).clone();
            reference.recompute_consonance(&params);
            actual.recompute_consonance(&changed_params);
            observer.process(&audio, &vec![0.0; audio.len()]);
            let excluded = observer.perception();
            assert_eq!(actual.acoustic.consonance_kernel.a, 0.0);
            assert_eq!(
                actual.acoustic.consonance_kernel.b.to_bits(),
                reference.acoustic.consonance_kernel.b.to_bits()
            );
            assert_eq!(
                actual.acoustic.consonance_kernel.c.to_bits(),
                reference.acoustic.consonance_kernel.c.to_bits()
            );
            for (a, b) in [
                (
                    &actual.acoustic.harmonicity,
                    &reference.acoustic.harmonicity,
                ),
                (
                    &actual.acoustic.harmonicity01,
                    &reference.acoustic.harmonicity01,
                ),
                (
                    &actual.acoustic.roughness01,
                    &reference.acoustic.roughness01,
                ),
                (&excluded.h_scan, &reference.acoustic.harmonicity01),
                (&excluded.r_scan, &reference.acoustic.roughness01),
            ] {
                assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
            }
            let kernel = changed_params.consonance_field_kernel();
            for i in 0..excluded.score_scan.len() {
                assert_eq!(
                    excluded.score_scan[i].to_bits(),
                    kernel
                        .score(excluded.h_scan[i], excluded.r_scan[i])
                        .to_bits()
                );
            }
        }
        // New observers inherit the updated valuation; reset retains it as well.
        let mut born_after = updated.voice_observer(false);
        born_after.reset();
        assert_eq!(born_after.process(&audio).acoustic.consonance_kernel.a, 0.0);
    }

    #[test]
    fn incomplete_hops_are_rejected_before_state_changes() {
        let (geometry, params) = crate::runtime::body_metabolism_test_core();
        let mut stream = AnalysisStream::new(params, geometry);
        let hop = stream.hop_samples();
        for len in [hop / 2, 2 * hop + 1] {
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    stream.process(&vec![0.1; len]);
                }))
                .is_err()
            );
        }
        let mut fresh = stream.clone();
        stream.reset();
        let audio = vec![0.03; hop];
        assert_eq!(
            stream.process(&audio).acoustic.subjective_intensity,
            fresh.process(&audio).acoustic.subjective_intensity
        );
    }

    #[test]
    fn complete_hops_reset_and_empty_input_preserve_analysis_contract() {
        let (geometry, mut params) = crate::runtime::body_metabolism_test_core();
        let hop = geometry.hop;
        let mut stream = AnalysisStream::new(params.clone(), geometry.clone());
        stream.process(&vec![0.1; hop]);
        let mut reference = stream.analysis.frontend.clone();
        let mut expected = vec![0.0; geometry.space.n_bins()];
        for _ in 0..3 {
            let audio: Vec<_> = (0..hop).map(|i| 0.1 * (i as f32 * 0.13).sin()).collect();
            reference.process(&audio, &params);
            reference.linear_power_scan(&mut expected);
            let frame = stream.process(&audio);
            assert_eq!(
                frame
                    .acoustic
                    .power_scan
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
        let previous = stream.last().acoustic.subjective_intensity.clone();
        assert_eq!(stream.process(&[]).acoustic.subjective_intensity, previous);
        let update = LandscapeUpdate {
            roughness_aversion: Some(0.3),
            ..Default::default()
        };
        stream.apply_update(update);
        params.set_roughness_aversion(0.3);
        stream.reset();
        let mut fresh = AnalysisStream::new(params.clone(), geometry);
        let audio: Vec<_> = (0..hop).map(|i| 0.1 * (i as f32 * 0.11).sin()).collect();
        let actual = stream.process(&audio);
        let expected = fresh.process(&audio);
        for (a, b) in [
            (
                &actual.acoustic.subjective_intensity,
                &expected.acoustic.subjective_intensity,
            ),
            (&actual.acoustic.harmonicity, &expected.acoustic.harmonicity),
            (&actual.acoustic.roughness01, &expected.acoustic.roughness01),
        ] {
            assert_eq!(
                a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
        assert_eq!(
            actual.acoustic.consonance_kernel.score(0.4, 0.6).to_bits(),
            params.consonance_field_kernel().score(0.4, 0.6).to_bits()
        );
    }
}

#[cfg(test)]
mod onset_habituation_tests {
    use super::*;
    use crate::core::onset_habituation::OnsetHabituation;

    #[test]
    fn short_worker_window_and_band_boxcars_exclude_reset_transients() {
        let mut config = crate::config::AppConfig::default();
        config.analysis.nfft = 512;
        config.analysis.hop_size = 512;
        config.validate().unwrap();
        let (_, mut params) = crate::runtime::body_metabolism_test_core();
        params.habituation.enabled = true;
        let geometry = AnalysisGeometry {
            space: crate::core::log2space::Log2Space::new(55.0, 8000.0, 96),
            hop: config.analysis.hop_size,
            window: config.analysis.nfft,
        };
        let mut stream = AnalysisStream::new(params.clone(), geometry).with_power(false);
        let hop = stream.hop_samples();
        assert_eq!(hop, 512);
        assert_eq!(stream.window_samples(), config.analysis.nfft);
        let mut observer = OnsetHabituation::new(
            &stream.last().acoustic.space,
            stream.analysis.frontend.band_energy().0,
            params.habituation,
            0.5,
            params.fs,
        );
        let mut audio = vec![0.0; hop];
        observer.settling_samples = stream.analysis.frontend.band_settling_samples();
        let mut attacks = Vec::new();
        for frame in 0..1100 {
            if (1000..1010).contains(&frame) {
                continue;
            }
            if frame == 1010 {
                observer.missing(10 * hop as u64);
                stream.reset();
                observer.restart_frontend(
                    stream.window_samples(),
                    stream.analysis.frontend.band_hop_counts(),
                    hop,
                );
            }
            for (i, value) in audio.iter_mut().enumerate() {
                let sample = frame * hop as u64 + i as u64;
                *value = (0.1
                    * (std::f64::consts::TAU * 440.0 * sample as f64 / f64::from(params.fs)).sin())
                    as f32;
            }
            stream.process(&audio);
            let end = (frame + 1) * hop as u64;
            observer.process(stream.analysis.frontend.band_energy().1, hop, end);
            if frame >= 1010 {
                for channel in observer.attacks_at(end) {
                    let recovered_hops = frame - 1009;
                    let hz = stream.analysis.frontend.band_energy().0[channel];
                    let boxcar_hops = stream.analysis.frontend.band_hop_counts()[channel];
                    println!(
                        "short-window attack channel={channel} hz={hz} recovered_hops={recovered_hops} boxcar_hops={boxcar_hops} window_samples={}",
                        stream.window_samples()
                    );
                    attacks.push((channel, recovered_hops));
                }
            }
        }
        assert!(
            attacks.is_empty(),
            "supported short window retained reset transients: {attacks:?}"
        );
    }

    // Reusing the worker window excludes reconstruction transients from evidence.
    #[test]
    fn continuous_pcm_after_gap_does_not_create_an_attack() {
        let (geometry, mut params) = crate::runtime::body_metabolism_test_core();
        params.habituation.enabled = true;
        let fs = params.fs;
        let mut stream = AnalysisStream::new(params.clone(), geometry).with_power(false);
        let mut observer = OnsetHabituation::new(
            &stream.last().acoustic.space,
            stream.analysis.frontend.band_energy().0,
            params.habituation,
            0.5,
            fs,
        );
        let hop = stream.hop_samples();
        let mut audio = vec![0.0; hop];
        observer.settling_samples = stream.analysis.frontend.band_settling_samples();
        let make_audio = |audio: &mut [f32], start: u64| {
            for (i, value) in audio.iter_mut().enumerate() {
                *value = (0.1
                    * (std::f64::consts::TAU * 440.0 * (start + i as u64) as f64 / f64::from(fs))
                        .sin()) as f32;
            }
        };
        for frame in 0..1000 {
            make_audio(&mut audio, frame * hop as u64);
            stream.process(&audio);
            observer.process(
                stream.analysis.frontend.band_energy().1,
                hop,
                (frame + 1) * hop as u64,
            );
        }
        let before = observer.state.clone();
        let mut continuous = stream.clone();
        let mut continuous_observer = observer.clone();
        for frame in 1000..1010 {
            make_audio(&mut audio, frame * hop as u64);
            continuous.process(&audio);
        }
        continuous_observer.missing(10 * hop as u64);
        observer.missing(10 * hop as u64);
        stream.reset();
        observer.restart_frontend(
            stream.window_samples(),
            stream.analysis.frontend.band_hop_counts(),
            hop,
        );
        continuous_observer.restart_frontend(
            continuous.window_samples(),
            continuous.analysis.frontend.band_hop_counts(),
            hop,
        );
        assert_eq!(before, observer.state);
        let mut rises = Vec::new();
        for frame in 1010..1210 {
            make_audio(&mut audio, frame * hop as u64);
            stream.process(&audio);
            continuous.process(&audio);
            observer.process(
                stream.analysis.frontend.band_energy().1,
                hop,
                (frame + 1) * hop as u64,
            );
            continuous_observer.process(
                continuous.analysis.frontend.band_energy().1,
                hop,
                (frame + 1) * hop as u64,
            );
            assert!(
                continuous_observer
                    .state
                    .iter()
                    .zip(&before)
                    .all(|(a, b)| a <= b)
            );
            if (frame - 1010) * (hop as u64) < stream.window_samples() as u64 {
                assert_eq!(
                    observer.state, before,
                    "recovery window must freeze the scan"
                );
            }
            for channel in observer.attacks_at((frame + 1) * hop as u64) {
                println!(
                    "unexpected attack channel={channel} hz={} recovered_hops={} window_samples={} boxcar_hops={}",
                    stream.analysis.frontend.band_energy().0[channel],
                    frame - 1009,
                    stream.window_samples(),
                    stream.analysis.frontend.band_hop_counts()[channel]
                );
            }
            let center = stream
                .analysis
                .frontend
                .band_energy()
                .0
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| (*a - 440.0).abs().total_cmp(&(*b - 440.0).abs()))
                .unwrap()
                .0;
            println!(
                "band_hz={} reset_energy={} continuous_energy={}",
                stream.analysis.frontend.band_energy().0[center],
                stream.analysis.frontend.band_energy().1[center],
                continuous.analysis.frontend.band_energy().1[center]
            );
            let largest_rise = observer
                .state
                .iter()
                .zip(&before)
                .map(|(a, b)| a - b)
                .fold(0.0_f32, f32::max);
            println!(
                "gap recovery frame={frame} end={} largest_rise={largest_rise}",
                (frame + 1) * hop as u64
            );
            rises.push(largest_rise);
        }
        assert_eq!(
            rises[0], 0.0,
            "the first post-gap hop must not use pre-gap energy"
        );
        assert!(
            rises.iter().all(|&rise| rise == 0.0),
            "unchanged stationary PCM gained attack habituation after a gap"
        );
    }
}
