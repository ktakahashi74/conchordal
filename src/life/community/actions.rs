use super::{Community, RuntimePopulationState, SpawnParams, SpawnReason};
use crate::core::landscape::{Landscape, LandscapeUpdate};
use crate::life::flora::Flora;
use crate::life::rain::Rain;
use crate::scenario::control::MIN_FREQ_HZ;
use crate::scenario::{Action, RespawnPolicy, SpawnStrategy, VoiceSpec};
use rand::{SeedableRng, rngs::SmallRng};
use tracing::warn;

impl Community {
    pub fn apply_action(&mut self, action: Action, landscape: &Landscape) {
        match action {
            Action::Finish => {
                self.abort_requested = true;
            }
            Action::PlaceFlora {
                origin,
                flora_id,
                spec,
                extent_hz,
                seeding,
            } => {
                self.has_placed_source = true;
                self.has_placed_observer = true;
                let landscape = landscape.at_site(spec.site_id);
                let mut flora = Flora::new(
                    flora_id,
                    spec,
                    extent_hz,
                    seeding,
                    self.seed,
                    landscape,
                    self.time.fs,
                    self.time.hop,
                );
                flora.origin = origin;
                if let Some(gap) = &mut flora.span_gap {
                    if let Some((params, period)) = self.onset_habituation_config {
                        gap.configure(params, period);
                    }
                    gap.trace_enabled = self.auto_observe.is_some();
                }
                if let Some((params, _)) = self.onset_habituation_config {
                    flora.configure_respond(params);
                }
                self.flora.push(flora);
            }
            Action::UpdateFlora { flora_id, patch } => {
                if let Some(flora) = self.flora.iter_mut().find(|flora| flora.id == flora_id) {
                    flora.apply_patch(&patch);
                } else {
                    warn!(flora_id, "Update ignored for unknown Flora");
                }
            }
            Action::ReleaseFlora { flora_id, fade_sec } => {
                if let Some(flora) = self.flora.iter_mut().find(|flora| flora.id == flora_id) {
                    flora.release(fade_sec);
                } else {
                    warn!(flora_id, "Release ignored for unknown Flora");
                }
            }
            Action::PlaceRain {
                origin,
                rain_id,
                spec,
                extent_hz,
                target,
            } => {
                self.has_placed_source = true;
                let landscape = landscape.at_site(spec.site_id);
                let mut rain = Rain::new(
                    rain_id,
                    spec,
                    extent_hz,
                    target,
                    self.seed,
                    landscape,
                    self.time.fs,
                    self.time.hop,
                );
                rain.origin = origin;
                self.has_placed_observer |= rain.needs_observer();
                rain.trace_enabled = self.auto_observe.is_some();
                self.rain.push(rain);
            }
            Action::UpdateRain { rain_id, patch } => {
                if let Some(rain) = self.rain.iter_mut().find(|rain| rain.id() == rain_id) {
                    rain.apply_patch(&patch);
                } else {
                    warn!(rain_id, "Update ignored for unknown Rain");
                }
            }
            Action::ReleaseRain { rain_id, fade_sec } => {
                if let Some(rain) = self.rain.iter_mut().find(|rain| rain.id() == rain_id) {
                    rain.release(fade_sec);
                } else {
                    warn!(rain_id, "Release ignored for unknown Rain");
                }
            }
            Action::Spawn {
                origin,
                population_id,
                ids,
                spec,
                strategy,
            } => {
                self.on_spawn_action(population_id, ids, spec, strategy, landscape);
                self.populations
                    .get_mut(&population_id)
                    .expect("spawned population")
                    .origin = origin;
            }
            Action::UpdatePopulation {
                population_id,
                patch,
            } => {
                self.on_update_population_action(population_id, patch);
            }
            Action::ReleasePopulation {
                population_id,
                fade_sec,
            } => {
                self.on_release_population_action(population_id, fade_sec);
            }
            Action::SetRespawnPolicy {
                population_id,
                policy,
                settle_strategy,
                capacity,
                min_c_level,
                background_death_rate_per_sec,
            } => {
                self.set_population_respawn_policy(
                    population_id,
                    policy,
                    settle_strategy,
                    capacity,
                    min_c_level,
                    background_death_rate_per_sec,
                );
            }
            Action::SetPopulationCrowdingTarget {
                population_id,
                same_population_visible,
                other_population_visible,
            } => {
                self.set_population_crowding_target(
                    population_id,
                    same_population_visible,
                    other_population_visible,
                );
            }
            Action::UpdateLandscape { update } => {
                self.merge_landscape_update(update);
            }
            Action::SetGlobalCoupling { value } => {
                self.global_coupling = value.max(0.0);
            }
            Action::SetRoughnessAversion { value } => {
                self.on_set_roughness_aversion(value);
            }
            #[cfg(feature = "research")]
            Action::SetSupportPreference { axis, value } => {
                let mut update = LandscapeUpdate::default();
                if axis < 3 && value.is_finite() && (axis != 2 || value >= 0.) {
                    update.research.support_preference[axis] = Some(value);
                    self.merge_landscape_update(update);
                } else {
                    tracing::warn!("invalid harmonic support preference ignored");
                }
            }
            #[cfg(feature = "research")]
            Action::FollowHarmonicRelations { weight } => {
                if weight.is_finite() && (-1. ..=1.).contains(&weight) {
                    self.merge_landscape_update(LandscapeUpdate {
                        research: crate::core::landscape::ResearchLandscapeUpdate {
                            harmonic_relations_weight: Some(weight),
                            ..Default::default()
                        },

                        ..LandscapeUpdate::default()
                    });
                } else {
                    tracing::warn!(
                        "follow_harmonic_relations requires a finite weight in [-1,1]; ignored"
                    );
                }
            }
            #[cfg(feature = "research")]
            Action::FollowHarmonicContinuation { weight } => {
                if weight.is_finite() && (-1. ..=1.).contains(&weight) {
                    self.merge_landscape_update(LandscapeUpdate {
                        research: crate::core::landscape::ResearchLandscapeUpdate {
                            harmonic_continuation_weight: Some(weight),
                            ..Default::default()
                        },

                        ..LandscapeUpdate::default()
                    });
                } else {
                    tracing::warn!(
                        "follow_harmonic_continuation requires a finite weight in [-1,1]; ignored"
                    );
                }
            }
            Action::SetHarmonicityPreference { value } => {
                self.merge_landscape_update(LandscapeUpdate {
                    harmonicity_preference: Some(value),
                    ..LandscapeUpdate::default()
                });
            }
        }
    }

    fn on_spawn_action(
        &mut self,
        population_id: u64,
        ids: crate::scenario::SpawnIds,
        spec: VoiceSpec,
        strategy: Option<SpawnStrategy>,
        landscape: &Landscape,
    ) {
        let spawn_seq = self.spawn_counter;
        self.spawn_counter = self.spawn_counter.wrapping_add(1);
        let seed = self.spawn_seed(population_id, ids.len(), spawn_seq);
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut reserved = Vec::with_capacity(ids.len());
        let total = ids.len().max(1);
        // A Voice chooses its place in the field heard where it stands.
        let local = landscape.at_site(spec.control.body.site_id);
        for member_idx in 0..ids.len() {
            let id = match &ids {
                crate::scenario::SpawnIds::Assigned(ids) => ids[member_idx],
                crate::scenario::SpawnIds::Allocate(_) => self.allocate_runtime_id(),
            };
            let freq_hz = strategy
                .as_ref()
                .map(|strat| {
                    self.resolve_strategy_frequency(
                        strat,
                        local,
                        &mut rng,
                        &reserved,
                        (member_idx, total),
                        super::frequency::SpawnCondition::new(Some(&spec.control), true),
                    )
                })
                .unwrap_or(spec.control.pitch.freq)
                .max(MIN_FREQ_HZ);
            #[cfg(feature = "research")]
            if !self.harmonic_spawn_allowed(landscape, &spec.control, freq_hz) {
                continue;
            }
            self.spawn_one(
                SpawnParams {
                    id,
                    population_id,
                    member_idx,
                    resolved_freq_hz: freq_hz,
                    parent_id: None,
                    parent_generation: None,
                    reason: SpawnReason::Initial,
                    spacing_met: None,
                },
                &spec,
                landscape,
            );
            reserved.push(freq_hz);
        }
        self.ensure_population_state(population_id, spec, strategy, total);
    }

    fn ensure_population_state(
        &mut self,
        population_id: u64,
        spec: VoiceSpec,
        strategy: Option<SpawnStrategy>,
        member_count: usize,
    ) {
        let capture_loo =
            spec.needs_loo_observer() || self.loo_plan.binary_search(&population_id).is_ok();
        let current_members = self
            .voices
            .iter()
            .filter(|v| v.metadata.population_id == population_id)
            .count();
        if let Some(population) = self.populations.get_mut(&population_id) {
            // Runtime currently allows multiple Spawn actions with the same population_id.
            // In that case we treat it as "refresh population template/strategy" while preserving
            // existing runtime policies. New Spawn implicitly re-activates the population.
            population.capture_loo |= capture_loo;
            population.template = spec;
            population.strategy = strategy;
            population.released = false;
            population.spawn_count_hint = member_count.max(1);
            population.next_member_idx = population.next_member_idx.max(current_members);
            return;
        }
        self.populations.insert(
            population_id,
            RuntimePopulationState {
                capture_loo,
                origin: None,
                template: spec,
                strategy,
                respawn_policy: RespawnPolicy::None,
                respawn_settle_strategy: None,
                respawn_capacity: 1,
                respawn_min_c_level: None,
                respawn_background_death_rate_per_sec: 0.0,
                crowding_target_same: true,
                crowding_target_other: false,
                released: false,
                next_member_idx: current_members.max(member_count),
                spawn_count_hint: member_count.max(1),
            },
        );
    }

    fn on_update_population_action(
        &mut self,
        population_id: u64,
        patch: crate::scenario::control::ControlUpdate,
    ) {
        // Population-wide runtime semantics:
        // updates apply to all current members with matching population_id.
        if let Some(population) = self.populations.get(&population_id) {
            let mut proposed = population.template.control.clone();
            proposed.apply_update(&patch);
            if let Err(error) = proposed.validate_pitch_application() {
                warn!("Update: population {population_id} rejected update: {error}");
                return;
            }
        }
        let mut updated = 0usize;
        for voice in self
            .voices
            .iter_mut()
            .filter(|v| v.metadata.population_id == population_id)
        {
            let field = self
                .research
                .sequence_site(voice.effective_control.body.site_id);
            if let Err(err) = voice.apply_patch_with_landscape(&patch, field) {
                warn!(
                    "Update: voice {} (population {population_id}) rejected update: {err}",
                    voice.id()
                );
            } else {
                updated += 1;
            }
        }
        if updated == 0 {
            warn!("Update: no active members found for population {population_id}");
        }
        self.apply_population_update(population_id, &patch);
    }

    fn apply_population_update(
        &mut self,
        population_id: u64,
        update: &crate::scenario::control::ControlUpdate,
    ) {
        if let Some(population) = self.populations.get_mut(&population_id) {
            population.template.control.apply_update(update);
        }
    }

    pub(crate) fn release_for_end(&mut self) {
        for (&id, population) in &mut self.populations {
            if population.released {
                continue;
            }
            let mut has_members = false;
            for voice in self
                .voices
                .iter_mut()
                .filter(|v| v.metadata.population_id == id)
            {
                voice.start_remove_fade(population.template.control.body.envelope.release_sec);
                has_members = true;
            }
            if has_members {
                population.released = true;
            }
        }
        for source in self.placed_mut() {
            source.release_at_scenario_end();
        }
    }

    fn on_release_population_action(&mut self, population_id: u64, fade_sec: f32) {
        // Population-wide runtime semantics:
        // release applies to all current members with matching population_id.
        let fade_sec = fade_sec.max(0.0);
        let mut released = 0usize;
        for voice in self
            .voices
            .iter_mut()
            .filter(|v| v.metadata.population_id == population_id)
        {
            voice.start_remove_fade(fade_sec);
            released += 1;
        }
        if released == 0 {
            warn!("Release: no active members found for population {population_id}");
        }
        self.mark_population_released(population_id);
    }

    fn mark_population_released(&mut self, population_id: u64) {
        if let Some(population) = self.populations.get_mut(&population_id) {
            population.released = true;
        }
    }

    fn set_population_respawn_policy(
        &mut self,
        population_id: u64,
        policy: RespawnPolicy,
        settle_strategy: Option<SpawnStrategy>,
        capacity: usize,
        min_c_level: Option<f32>,
        background_death_rate_per_sec: f32,
    ) {
        if let Some(population) = self.populations.get_mut(&population_id) {
            population.respawn_policy = policy;
            population.respawn_settle_strategy = settle_strategy;
            population.respawn_capacity = capacity.max(1);
            population.respawn_min_c_level = min_c_level.map(|value| value.clamp(0.0, 1.0));
            population.respawn_background_death_rate_per_sec =
                background_death_rate_per_sec.max(0.0);
        } else {
            warn!("SetRespawnPolicy: unknown population {population_id}");
        }
    }

    fn set_population_crowding_target(
        &mut self,
        population_id: u64,
        same_population_visible: bool,
        other_population_visible: bool,
    ) {
        if let Some(population) = self.populations.get_mut(&population_id) {
            population.crowding_target_same = same_population_visible;
            population.crowding_target_other = other_population_visible;
        } else {
            warn!("SetPopulationCrowdingTarget: unknown population {population_id}");
        }
    }

    fn on_set_roughness_aversion(&mut self, value: f32) {
        let update = LandscapeUpdate {
            roughness_aversion: Some(value),
            ..LandscapeUpdate::default()
        };
        self.merge_landscape_update(update);
    }

    fn merge_landscape_update(&mut self, update: LandscapeUpdate) {
        self.pending_update.get_or_insert_default().merge(update);
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{spawn_spec_with_freq, test_pop};
    use super::*;
    use crate::life::voice::SoundBody;
    use crate::scenario::control::{ControlUpdate, PitchMode};

    #[test]
    #[ignore = "release capacity calibration, not an acceptance timing test"]
    fn score_patch_capacity_measurement() {
        let mut pop = test_pop();
        let landscape = Landscape::default();
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 1,
                ids: vec![1].into(),
                spec: spawn_spec_with_freq(220.0),
                strategy: None,
            },
            &landscape,
        );
        let budget = std::time::Duration::from_secs_f64(512.0 / 48000.0);
        let mut count = 0usize;
        let start = crate::clock::Instant::now();
        loop {
            for i in 0..64 {
                let patch = ControlUpdate {
                    amp: Some(std::hint::black_box(0.1 + (i % 2) as f32 * 0.01)),
                    ..Default::default()
                };
                pop.apply_action(
                    std::hint::black_box(Action::UpdatePopulation {
                        population_id: 1,
                        patch,
                    }),
                    &landscape,
                );
            }
            if start.elapsed() > budget {
                break;
            }
            count += 64;
        }
        let elapsed = start.elapsed().as_secs_f64();
        let capacity = 1usize << count.ilog2();
        eprintln!(
            "score capacity: completed_within_hop={count} elapsed_sec={elapsed:.9} C={capacity} action_bytes={} B={}",
            size_of::<Action>(),
            capacity * size_of::<Action>()
        );
    }

    #[test]
    fn update_applies_to_population_members() {
        let mut pop = test_pop();
        let landscape = Landscape::default();
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 1,
                ids: vec![10, 11].into(),
                spec: spawn_spec_with_freq(220.0),
                strategy: None,
            },
            &landscape,
        );
        let update = ControlUpdate {
            amp: Some(0.42),
            ..ControlUpdate::default()
        };
        pop.apply_action(
            Action::UpdatePopulation {
                population_id: 1,
                patch: update,
            },
            &landscape,
        );
        for voice in &pop.voices {
            assert!((voice.effective_control.body.amp - 0.42).abs() <= 1e-6);
        }
    }

    #[test]
    fn release_marks_population_members() {
        let mut pop = test_pop();
        let landscape = Landscape::default();
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 1,
                ids: vec![21, 22].into(),
                spec: spawn_spec_with_freq(220.0),
                strategy: None,
            },
            &landscape,
        );
        pop.apply_action(
            Action::ReleasePopulation {
                population_id: 1,
                fade_sec: 0.05,
            },
            &landscape,
        );
        let released: Vec<u64> = pop
            .voices
            .iter()
            .filter(|v| v.release.remove_pending)
            .map(|v| v.id())
            .collect();
        assert_eq!(released.len(), 2);
        assert!(released.contains(&21));
        assert!(released.contains(&22));
    }

    #[test]
    fn spawn_without_strategy_keeps_spec_frequency() {
        let mut pop = test_pop();
        let landscape = Landscape::default();
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 6,
                ids: vec![60].into(),
                spec: spawn_spec_with_freq(275.0),
                strategy: None,
            },
            &landscape,
        );
        let spawned = pop.voices.first().expect("spawned");
        assert!((spawned.body.base_freq_hz() - 275.0).abs() <= 1e-6);
    }

    #[test]
    fn spawn_strategy_respects_free_pitch_mode() {
        let mut pop = test_pop();
        let landscape = Landscape::default();
        let mut spec = spawn_spec_with_freq(110.0);
        spec.control.pitch.mode = PitchMode::Free;
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 1,
                ids: vec![1].into(),
                spec,
                strategy: Some(SpawnStrategy::Linear {
                    start_freq: 220.0,
                    end_freq: 220.0,
                }),
            },
            &landscape,
        );
        let voice = pop.voices.first().expect("spawned");
        assert_eq!(voice.effective_control.pitch.mode, PitchMode::Free);
        assert!((voice.effective_control.pitch.freq - 220.0).abs() <= 1e-6);
    }
}
