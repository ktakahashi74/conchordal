use super::synchronous::SynchronousAnalysis;
use crate::core::landscape::{Landscape, LandscapeParams, LandscapeUpdate};
use crate::core::nsgt_rt::RtNsgtKernelLog2;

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
    tonal_context: Option<crate::core::tonal_context::Context>,
    pitch_set: Option<crate::core::tonal_context::pitch_set::Tracker>,
}

impl AnalysisStream {
    #[cfg(test)]
    pub(crate) fn aud_m1_shadow_diagnostic(&self) -> serde_json::Value {
        self.analysis.frontend.diagnostic()
    }

    pub fn new(params: LandscapeParams, nsgt_rt: RtNsgtKernelLog2) -> Self {
        let mut analysis = SynchronousAnalysis::new(nsgt_rt, &params);
        // Live analysis publishes raw perception; the worker derives consonance.
        let ref_peak = analysis.landscape.acoustic.roughness_ref_peak;
        analysis.landscape = Landscape::new(analysis.nsgt.space().clone());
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
            tonal_context: None,
            pitch_set: None,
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

    pub(crate) fn enable_tonal_context(
        &mut self,
        decoder: std::sync::Arc<crate::core::tonal_context::Decoder>,
    ) {
        self.tonal_context = Some(crate::core::tonal_context::Context::new(
            decoder,
            self.next_sample,
        ));
    }

    pub(crate) fn enable_pitch_set(&mut self, weight: f64) {
        assert_eq!(self.params.fs, 48000.);
        self.analysis.landscape.ecology.pitch_set_weight = weight;
        self.pitch_set = Some(crate::core::tonal_context::pitch_set::Tracker::new(
            self.tonal_context.as_ref().is_some_and(|s| s.valid()),
            self.hop_samples(),
            self.window_samples(),
            self.next_sample,
        ));
    }

    pub(crate) fn tonal_snapshot(
        &self,
    ) -> Option<std::sync::Arc<crate::core::tonal_context::Snapshot>> {
        self.tonal_context.as_ref().and_then(|s| s.snapshot())
    }

    pub(crate) fn new_tonal_observer(
        &self,
        birth: bool,
    ) -> Option<crate::core::tonal_context::Context> {
        self.tonal_context.as_ref().map(|s| {
            if birth {
                s.clone()
            } else {
                s.fresh(self.next_sample)
            }
        })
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

    pub(crate) fn gap_to(&mut self, sample: u64) {
        let window = self.window_samples();
        let hop = self.hop_samples();
        if let Some(state) = &mut self.onset_habituation {
            state.missing(sample.saturating_sub(self.next_sample));
            state.restart_frontend(window, self.analysis.frontend.band_hop_counts(), hop);
        }
        if let Some(state) = &mut self.tonal_context {
            state.invalidate();
        }
        if let Some(state) = &mut self.pitch_set {
            state.gap(sample);
        }
        let pitch_set_weight = self.analysis.landscape.ecology.pitch_set_weight;
        let support_weights = self.analysis.landscape.harmonic.support_weights;
        self.analysis.reset(&self.params);
        self.analysis.landscape.harmonic.support_weights = support_weights;
        self.analysis.landscape.ecology.pitch_set_weight = pitch_set_weight;
        self.next_sample = sample;
        self.analysis.landscape.ecology.pitch_set =
            self.pitch_set.as_ref().and_then(|s| s.snapshot());
        self.analysis.landscape.acoustic.onset_habituation_known = false;
    }

    pub(crate) fn resource_power(&self) -> Option<&[f32]> {
        self.analysis.nsgt.resource_power()
    }

    pub(crate) fn enable_resource_power(&mut self) {
        self.analysis.nsgt.enable_resource_power();
    }

    pub(crate) fn with_nsgt_power(mut self, enabled: bool) -> Self {
        self.analysis.nsgt_enabled = enabled;
        self
    }

    pub(crate) fn nsgt_power_enabled(&self) -> bool {
        self.analysis.nsgt_enabled
    }

    /// Reports are the only reader of spectral history; it summarizes NSGT power.
    pub(crate) fn with_spectral_history(mut self, enabled: bool) -> Self {
        self.spectral_history = enabled;
        self
    }

    pub(crate) fn spectral_history_enabled(&self) -> bool {
        self.spectral_history && self.nsgt_power_enabled()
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
            tonal_context: None,
            pitch_set: None,
        };
        // Display-only support belongs to the mixed habitat, not LOO consumers.
        if self.support_display_planned {
            observer.analysis.potentials.support_active = observer.support_buffers.is_some()
                && (observer
                    .analysis
                    .landscape
                    .harmonic
                    .support_weights
                    .active()
                    || observer.support_history_planned);
            if !observer.analysis.potentials.support_active {
                observer.analysis.landscape.harmonic.support = None;
            }
        }
        if observer.onset_habituation.is_none() {
            observer
                .analysis
                .landscape
                .acoustic
                .onset_habituation_state_scan = std::sync::Arc::from([]);
            observer.analysis.landscape.acoustic.onset_habituation_known = false;
        }
        // Voice observers consume H/R only, even when the mixed stream feeds Flora.
        observer.analysis.nsgt.disable_resource_power();
        observer.analysis.nsgt_enabled = false;
        #[cfg(test)]
        if self.analysis.legacy.is_some() {
            observer.analysis.nsgt_enabled = true;
        }
        observer
    }

    pub(crate) fn site_observer(&self, f: &super::loo::SitePcm) -> Self {
        let mut stream = self.voice_observer(f.onset);
        if f.resource_power {
            stream.enable_resource_power();
            stream.analysis.nsgt_enabled = true;
        }
        if f.tonal {
            stream.tonal_context = self.new_tonal_observer(true);
        }
        stream.analysis.landscape.ecology.pitch_set_weight = 0.;
        stream.analysis.landscape.ecology.pitch_set = None;
        stream
    }

    pub(crate) fn retain_site_components(&mut self, plan: &super::loo::SitePcm) {
        if !plan.resource_power && self.analysis.nsgt_enabled {
            self.analysis.nsgt_enabled = false;
            self.analysis.nsgt.disable_resource_power();
        }
        if !plan.onset && self.onset_habituation.take().is_some() {
            self.analysis
                .landscape
                .acoustic
                .onset_habituation_state_scan = std::sync::Arc::from([]);
            self.analysis.landscape.acoustic.onset_habituation_known = false;
        }
        if !plan.tonal {
            self.tonal_context = None;
        }
    }

    pub(crate) fn resource_observer(&mut self) -> RtNsgtKernelLog2 {
        self.analysis.nsgt.enable_resource_power();
        self.analysis.nsgt.clone()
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
        self.analysis.nsgt.nfft()
    }
    pub(crate) fn hop_samples(&self) -> usize {
        self.analysis.nsgt.hop()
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
    /// Valid only while both front ends saw the same history and this stream has no NSGT
    /// power to advance; see `adopt_frontend`.
    pub(crate) fn process_from(
        &mut self,
        audio: &[f32],
        source: Option<&AnalysisStream>,
    ) -> &Landscape {
        debug_assert!(source.is_none() || !self.analysis.nsgt_enabled);
        if !audio.is_empty() {
            assert_eq!(audio.len(), self.hop_samples(), "one complete analysis hop");
            if self.pitch_set.is_none()
                && let Some(state) = &mut self.tonal_context
            {
                state.process(audio);
            }
            match source {
                Some(source) => self.analysis.copy_spectral(&source.analysis, &self.params),
                None => self.analysis.process_spectral(audio, 1, &self.params, true),
            }
            if let Some(ps) = &mut self.pitch_set {
                let mass = self.analysis.landscape.acoustic.loudness_mass;
                let gate = mass.is_finite() && mass > self.params.roughness_ref_eps.max(1e-12);
                if let Some(tc) = &mut self.tonal_context {
                    tc.process_with_pitch_set(audio, self.next_sample, gate, ps);
                } else {
                    ps.process_standalone(audio, self.next_sample, gate);
                }
                self.analysis.landscape.ecology.pitch_set = ps.snapshot();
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
        if let Some(state) = &mut self.tonal_context {
            state.invalidate();
        }
        let pitch_set_weight = self.analysis.landscape.ecology.pitch_set_weight;
        let support_weights = self.analysis.landscape.harmonic.support_weights;
        self.analysis.reset(&self.params);
        self.analysis.landscape.harmonic.support_weights = support_weights;
        self.analysis.landscape.ecology.pitch_set_weight = pitch_set_weight;
        self.next_sample = 0;
        if self.pitch_set.is_some() {
            self.enable_pitch_set(pitch_set_weight);
        }
        self.analysis.landscape.acoustic.onset_habituation_known = false;
    }

    pub fn apply_update(&mut self, upd: LandscapeUpdate) {
        if let Some(weight) = upd.harmonic_relations_weight
            && weight.is_finite()
            && (-1. ..=1.).contains(&weight)
        {
            self.analysis.landscape.harmonic.relations_weight = weight;
            self.support_history_planned |= weight != 0.;
        }
        if let Some(weight) = upd.harmonic_continuation_weight
            && weight.is_finite()
            && (-1. ..=1.).contains(&weight)
        {
            self.analysis.landscape.harmonic.continuation_weight = weight;
            self.support_history_planned |= weight != 0.;
        }
        for (axis, value) in upd.support_preference.into_iter().enumerate() {
            if let Some(value) = value {
                self.analysis
                    .landscape
                    .harmonic
                    .support_weights
                    .set(axis, value);
                self.analysis.potentials.support_active = self.support_buffers.is_some()
                    && (self.analysis.landscape.harmonic.support_weights.active()
                        || self.support_history_planned
                        || self.support_display_planned);
                if !self.analysis.potentials.support_active {
                    self.analysis.landscape.harmonic.support = None;
                }
            }
        }
        if upd.harmonic_relations_weight.is_some() || upd.harmonic_continuation_weight.is_some() {
            self.analysis.potentials.support_active = self.support_buffers.is_some()
                && (self.analysis.landscape.harmonic.support_weights.active()
                    || self.support_history_planned
                    || self.support_display_planned);
            if !self.analysis.potentials.support_active {
                self.analysis.landscape.harmonic.support = None;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pitch_set_scene_reset_restarts_without_reviving_tc() {
        let (nsgt, params) = crate::runtime::body_metabolism_test_core();
        let mut stream = AnalysisStream::new(params, nsgt).with_nsgt_power(false);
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
        assert!(site.pitch_set.is_none() && site.voice_observer(true).pitch_set.is_none());
        let pcm: Vec<_> = (0..51200)
            .map(|n| (0.1 * (std::f64::consts::TAU * 220. * n as f64 / 48000.).sin()) as f32)
            .collect();
        for hop in pcm.chunks(512) {
            stream.process(hop);
        }
        let before = stream.last().ecology.pitch_set.clone().unwrap();
        assert!(stream.tonal_snapshot().is_some());
        stream.reset();
        assert!(stream.last().ecology.pitch_set.is_none());
        for hop in pcm.chunks(512) {
            stream.process(hop);
        }
        let after = stream.last().ecology.pitch_set.as_ref().unwrap();
        assert_eq!(before.exposure, after.exposure);
        assert!(stream.tonal_snapshot().is_none());
    }

    #[test]
    fn onset_habituation_has_one_optional_owner_and_reset_invalidates_publication() {
        let (nsgt, params) = crate::runtime::body_metabolism_test_core();
        let mut stream = AnalysisStream::new(params, nsgt).with_nsgt_power(false);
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
    fn disabling_nsgt_preserves_perception_and_does_not_advance_its_state() {
        let (nsgt, params) = crate::runtime::body_metabolism_test_core();
        let mut frozen = nsgt.clone();
        let mut enabled = AnalysisStream::new(params.clone(), nsgt.clone());
        let mut disabled = AnalysisStream::new(params.clone(), nsgt).with_nsgt_power(false);
        let mut last_audio = Vec::new();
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
            assert!(actual.acoustic.nsgt_power.iter().all(|&p| p == 0.0));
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
            last_audio = audio;
        }
        // A hidden push_without_analysis would make this next NSGT output differ.
        assert_eq!(
            disabled.analysis.nsgt.process_hop(&last_audio),
            frozen.process_hop(&last_audio)
        );
    }

    #[test]
    fn voice_observers_drop_resource_work_without_changing_perception() {
        let (nsgt, params) = crate::runtime::body_metabolism_test_core();
        let geometry =
            crate::core::harmonic_support::Geometry::new(nsgt.space(), &params.harmonicity_kernel);
        let mut mixed = AnalysisStream::new(params, nsgt);
        mixed.enable_support(geometry, false);
        mixed.enable_resource_power();
        let audio: Vec<_> = (0..mixed.hop_samples())
            .map(|i| 0.03 * (i as f32 * 0.11).sin())
            .collect();
        for _ in 0..40 {
            mixed.process(&audio);
        }
        assert!(mixed.analysis.nsgt.resource_power().is_some());
        let mut voice = mixed.voice_observer(false);
        assert!(voice.analysis.nsgt.resource_power().is_none());
        let retained_power = voice.last().acoustic.nsgt_power.clone();
        for _ in 0..40 {
            assert!(!voice.analysis.nsgt_enabled);
            let expected = mixed.process(&audio);
            let actual = voice.process(&audio);
            assert_eq!(actual.acoustic.nsgt_power, retained_power);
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
        let (nsgt, params) = crate::runtime::body_metabolism_test_core();
        let mut original = AnalysisStream::new(params.clone(), nsgt).with_nsgt_power(false);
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
            &mut original,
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
        let (nsgt, params) = crate::runtime::body_metabolism_test_core();
        let mut stream = AnalysisStream::new(params, nsgt);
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
        let (mut nsgt, mut params) = crate::runtime::body_metabolism_test_core();
        nsgt.process_hop(&vec![0.1; nsgt.hop()]);
        let mut reference = nsgt.clone();
        let hop = nsgt.hop();
        let mut stream = AnalysisStream::new(params.clone(), nsgt);
        for len in [hop, hop, hop] {
            let audio: Vec<_> = (0..len).map(|i| 0.1 * (i as f32 * 0.13).sin()).collect();
            let expected = reference.process_hop(&audio);
            let frame = stream.process(&audio);
            assert_eq!(
                frame
                    .acoustic
                    .nsgt_power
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
        let (nsgt, _) = crate::runtime::body_metabolism_test_core();
        let mut fresh = AnalysisStream::new(params.clone(), nsgt);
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
        use crate::core::nsgt_kernel::{NsgtKernelLog2, NsgtLog2Config, PowerMode};
        let mut config = crate::config::AppConfig::default();
        config.analysis.nfft = 512;
        config.analysis.hop_size = 512;
        config.validate().unwrap();
        let (_, mut params) = crate::runtime::body_metabolism_test_core();
        params.habituation.enabled = true;
        let space = crate::core::log2space::Log2Space::new(55.0, 8000.0, 96);
        let kernel = NsgtKernelLog2::new(
            NsgtLog2Config {
                fs: params.fs,
                overlap: 0.0,
                nfft_override: Some(config.analysis.nfft),
                ..Default::default()
            },
            space,
            None,
            PowerMode::Coherent,
        );
        let mut stream = AnalysisStream::new(params.clone(), RtNsgtKernelLog2::new(kernel))
            .with_nsgt_power(false);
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
        let (nsgt, mut params) = crate::runtime::body_metabolism_test_core();
        params.habituation.enabled = true;
        let fs = params.fs;
        let mut stream = AnalysisStream::new(params.clone(), nsgt).with_nsgt_power(false);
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
