use super::{Action, AnalysisStream, Scenario};
use crate::core::tonal_context::Decoder;
use std::sync::Arc;

pub(super) struct AnalysisSetup {
    harmonic_relations: bool,
    tonal_decoder: Option<Arc<Decoder>>,
}

impl AnalysisSetup {
    pub(super) fn new(scenario: &Scenario) -> Self {
        let harmonic_relations = scenario.research.harmonic_relation_sources.is_some()
            || scenario
                .events
                .iter()
                .flat_map(|event| &event.actions)
                .any(|action| {
                    let valid = |w: f64| w.is_finite() && w != 0. && (-1. ..=1.).contains(&w);
                    match action {
                        Action::FollowHarmonicRelations { weight }
                        | Action::FollowHarmonicContinuation { weight } => valid(*weight),
                        Action::UpdateLandscape { update } => {
                            update.research.harmonic_relations_weight.is_some_and(valid)
                                || update
                                    .research
                                    .harmonic_continuation_weight
                                    .is_some_and(valid)
                        }
                        _ => false,
                    }
                });
        Self {
            harmonic_relations,
            tonal_decoder: None,
        }
    }

    pub(super) fn values_support(&self, scenario: &Scenario) -> bool {
        self.harmonic_relations || scenario.events.iter().flat_map(|event| &event.actions).any(|action| {
            matches!(action, crate::scenario::Action::SetSupportPreference { axis, value } if *axis < 3 && value.is_finite() && *value != 0. && (*axis != 2 || *value > 0.))
            || matches!(action, crate::scenario::Action::UpdateLandscape { update } if update.research.support_preference.iter().enumerate().any(|(axis, value)| value.is_some_and(|w| w.is_finite() && w != 0. && (axis != 2 || w > 0.))))
        })
    }

    pub(super) fn retains_support_history(&self) -> bool {
        self.harmonic_relations
    }

    pub(super) fn initialize_support(&self, analysis_stream: &mut AnalysisStream) {
        {
            analysis_stream.apply_update(crate::core::landscape::LandscapeUpdate {
                research: crate::core::landscape::ResearchLandscapeUpdate {
                    support_preference: [Some(0.); 3],
                    ..Default::default()
                },

                ..Default::default()
            });
        }
    }

    pub(super) fn initialize_tonal(
        &mut self,
        scenario: &Scenario,
        fs: f32,
        analysis_stream: &mut AnalysisStream,
    ) {
        let tonal_enabled = needs_tonal(scenario);
        self.tonal_decoder = (tonal_enabled && fs == 48000.)
            .then(|| std::sync::Arc::new(crate::core::tonal_context::Decoder::new()));
        {
            if let Some(decoder) = &self.tonal_decoder {
                analysis_stream.enable_tonal_context(decoder.clone());
            }
            if scenario.research.remember_pitch_set > 0. {
                analysis_stream.enable_pitch_set(scenario.research.remember_pitch_set);
            }
            if tonal_enabled && self.tonal_decoder.is_none() {
                tracing::warn!("follow_tonal_context requires 48000 Hz; queries remain unknown");
            }
        }
    }

    pub(super) fn with_listener_tonal(
        &self,
        mut listener_stream: AnalysisStream,
    ) -> AnalysisStream {
        if let Some(decoder) = &self.tonal_decoder {
            listener_stream.enable_tonal_context(decoder.clone());
        }
        listener_stream
    }
}

pub(super) fn needs_tonal(scenario: &Scenario) -> bool {
    scenario.research.observe_tonal_context || scenario.events.iter().flat_map(|e| &e.actions).any(
            |a| matches!(a, Action::Spawn { spec, .. } if spec.control.pitch.research.follow_tonal_context > 0.),
        )
}
