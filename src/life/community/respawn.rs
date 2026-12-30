use super::frequency::SpawnCondition;
use super::{
    Community, ParentCandidate, PendingEntry, RuntimePopulationState, SpawnParams, SpawnReason,
};
use crate::core::float::unit_gaussian;
use crate::core::landscape::Landscape;
use crate::core::peak_extraction::{PeakExtractConfig, extract_peaks_density};
use crate::life::relation_choice::RelationChoice;
use crate::life::voice::SoundBody;
use crate::scenario::control::{MAX_FREQ_HZ, MIN_FREQ_HZ};
use crate::scenario::{RespawnPeakBiasConfig, RespawnPolicy, SpawnStrategy};
use rand::{
    Rng, RngExt, SeedableRng, distr::Distribution, distr::weighted::WeightedIndex, rngs::SmallRng,
};
use std::collections::BTreeMap;

const RESPAWN_CANDIDATE_COUNT: usize = 16;
/// Wait before a refused seat draws new candidates: the window over which a Voice
/// hears the field before it proposes a pitch.
const RESPAWN_RETRY_SEC: f32 = 2.0;

#[cfg(test)]
impl Community {
    pub(crate) fn aud_m1_respawn(landscape: &Landscape) -> Vec<usize> {
        peak_bias_candidate_bins(
            landscape,
            landscape.acoustic.space.fmin,
            landscape.acoustic.space.fmax,
            RESPAWN_CANDIDATE_COUNT,
        )
    }
}

pub(super) fn weighted_parent_select<R: Rng + Clone>(
    parents: &[ParentCandidate],
    rng: &mut R,
) -> usize {
    debug_assert!(!parents.is_empty());
    let total: f32 = parents.iter().map(|p| p.energy.max(0.0)).sum();
    if total > 0.0 && total.is_finite() {
        let mut threshold = rng.random_range(0.0..total);
        for (i, p) in parents.iter().enumerate() {
            threshold -= p.energy.max(0.0);
            if threshold <= 0.0 {
                return i;
            }
        }
        parents.len() - 1
    } else {
        rng.random_range(0..parents.len())
    }
}

pub(super) fn peak_bias_gaussian_weight(delta_st: f32, sigma_st: f32) -> f32 {
    let sigma_st = if sigma_st.is_finite() {
        sigma_st.max(1e-3)
    } else {
        9.0
    };
    unit_gaussian(delta_st, sigma_st)
}

pub(super) fn peak_bias_same_band(
    parent_freq_hz: f32,
    candidate_freq_hz: f32,
    window_cents: f32,
) -> bool {
    if !parent_freq_hz.is_finite()
        || parent_freq_hz <= 0.0
        || !candidate_freq_hz.is_finite()
        || candidate_freq_hz <= 0.0
    {
        return false;
    }
    let window_cents = window_cents.max(0.0);
    (1200.0 * (candidate_freq_hz / parent_freq_hz).log2()).abs() <= window_cents
}

pub(super) fn peak_bias_parent_octave(
    parent_freq_hz: f32,
    candidate_freq_hz: f32,
    window_cents: f32,
) -> bool {
    if !parent_freq_hz.is_finite()
        || parent_freq_hz <= 0.0
        || !candidate_freq_hz.is_finite()
        || candidate_freq_hz <= 0.0
    {
        return false;
    }
    let delta_cents = 1200.0 * (candidate_freq_hz / parent_freq_hz).log2();
    let nearest_octave = (delta_cents / 1200.0).round();
    nearest_octave.abs() >= 1.0
        && (delta_cents - nearest_octave * 1200.0).abs() <= window_cents.max(0.0)
}

fn peak_bias_weights_and_peaks(
    landscape: &Landscape,
    min_hz: f32,
    max_hz: f32,
    candidate_count: usize,
) -> (Vec<f32>, Vec<usize>) {
    let candidate_count = candidate_count.max(1);
    let (voice_min, voice_max) = landscape.acoustic.space.voice_pitch_bounds();
    let min_hz = min_hz.min(max_hz).clamp(voice_min.max(1e-6), voice_max);
    let max_hz = max_hz.max(min_hz).clamp(min_hz, voice_max.max(min_hz));
    let mut weights = vec![0.0f32; landscape.acoustic.space.n_bins()];
    for (idx, &freq_hz) in landscape.acoustic.space.centers_hz.iter().enumerate() {
        if !freq_hz.is_finite() || freq_hz < min_hz || freq_hz > max_hz {
            continue;
        }
        let weight = landscape.acoustic.consonance_field_score_eff[idx].max(0.0);
        if weight.is_finite() {
            weights[idx] = weight;
        }
    }

    let mut cfg = PeakExtractConfig::normal();
    cfg.max_peaks = Some(candidate_count.saturating_mul(2));
    cfg.min_prominence_db_power = 0.5;
    cfg.min_sep_erb = 0.10;
    let mut bins: Vec<usize> = extract_peaks_density(&weights, &landscape.acoustic.space, &cfg)
        .into_iter()
        .filter_map(|peak| (weights[peak.bin_idx] > 0.0).then_some(peak.bin_idx))
        .collect();

    bins.sort_by(|a, b| {
        weights[*b]
            .partial_cmp(&weights[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    (weights, bins)
}

fn fill_and_truncate_candidate_bins(
    mut bins: Vec<usize>,
    weights: &[f32],
    candidate_count: usize,
) -> Vec<usize> {
    let candidate_count = candidate_count.max(1);
    if bins.len() < candidate_count {
        let mut ranked_bins: Vec<usize> = weights
            .iter()
            .enumerate()
            .filter_map(|(idx, weight)| (*weight > 0.0).then_some(idx))
            .collect();
        ranked_bins.sort_by(|a, b| {
            weights[*b]
                .partial_cmp(&weights[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for idx in ranked_bins {
            if bins.contains(&idx) {
                continue;
            }
            bins.push(idx);
            if bins.len() >= candidate_count {
                break;
            }
        }
    }

    bins.truncate(candidate_count);
    bins
}

pub(super) fn peak_bias_candidate_bins(
    landscape: &Landscape,
    min_hz: f32,
    max_hz: f32,
    candidate_count: usize,
) -> Vec<usize> {
    let (weights, peaks) = peak_bias_weights_and_peaks(landscape, min_hz, max_hz, candidate_count);
    fill_and_truncate_candidate_bins(peaks, &weights, candidate_count)
}

fn peak_bias_local_search_frequency(
    landscape: &Landscape,
    center_hz: f32,
    min_hz: f32,
    max_hz: f32,
    config: RespawnPeakBiasConfig,
    _relations: RelationChoice<'_>,
    is_allowed: impl Fn(f32) -> bool,
) -> f32 {
    let lo = min_hz.min(max_hz).max(MIN_FREQ_HZ);
    let hi = max_hz.max(min_hz).clamp(lo, MAX_FREQ_HZ);
    let center_hz = center_hz.clamp(lo, hi);
    debug_assert!(is_allowed(center_hz));
    let radius_log2 = (config.local_search_radius_st.max(0.0)) / 12.0;
    let step_log2 = (if config.local_search_step_st.is_finite() {
        config.local_search_step_st.max(1e-3)
    } else {
        0.05
    }) / 12.0;
    if radius_log2 <= 0.0 {
        return center_hz;
    }
    let center_log2 = center_hz.log2();
    let min_log2 = lo.log2().max(center_log2 - radius_log2);
    let max_log2 = hi.log2().min(center_log2 + radius_log2);
    let mut best_freq = center_hz;
    let mut best_score = landscape.evaluate_pitch_score(center_hz);
    #[cfg(feature = "research")]
    let mut best_index = 0;
    #[cfg(feature = "research")]
    let mut count = 1;
    let mut cur = min_log2;
    while cur <= max_log2 + 1e-6 {
        let freq_hz = 2.0f32.powf(cur).clamp(lo, hi);
        if is_allowed(freq_hz) {
            let score = landscape.evaluate_pitch_score(freq_hz);
            if score.is_finite() && (!best_score.is_finite() || score > best_score) {
                best_score = score;
                best_freq = freq_hz;
                #[cfg(feature = "research")]
                {
                    best_index = count;
                }
            }
            #[cfg(feature = "research")]
            {
                count += 1;
            }
        }
        cur += step_log2;
    }
    #[cfg(feature = "research")]
    if let Some(temporal) = _relations.temporal.filter(|u| u.active()) {
        let mut allowed = Vec::with_capacity(count);
        allowed.push(center_hz);
        let mut cur = min_log2;
        while cur <= max_log2 + 1e-6 {
            let frequency = 2.0f32.powf(cur).clamp(lo, hi);
            if is_allowed(frequency) {
                allowed.push(frequency);
            }
            cur += step_log2;
        }
        debug_assert_eq!(allowed.len(), count);
        let chosen = temporal.choose_scored(allowed.len(), best_index, |i| {
            let frequency = allowed[i];
            (
                Some(frequency.log2()),
                None,
                f64::from(landscape.evaluate_pitch_score(frequency)),
                false,
            )
        });
        return allowed[chosen];
    }
    best_freq
}

pub(super) fn choose_candidate_by_scene_score<R: Rng + Clone>(
    landscape: &Landscape,
    candidates: &[f32],
    rng: &mut R,
    _relations: RelationChoice<'_>,
) -> Option<f32> {
    if candidates.is_empty() {
        return None;
    }

    let mut scene_scores = Vec::with_capacity(candidates.len());
    let mut selection_weights = Vec::with_capacity(candidates.len());
    for &freq_hz in candidates {
        let scene_score = landscape.evaluate_pitch_score(freq_hz);
        scene_scores.push(scene_score);
        selection_weights.push(if scene_score.is_finite() {
            scene_score.max(0.0)
        } else {
            0.0
        });
    }

    #[cfg(feature = "research")]
    if let Some(temporal) = _relations.temporal.filter(|u| u.active()) {
        let mut weights = [0.; RESPAWN_CANDIDATE_COUNT];
        for (out, weight) in weights.iter_mut().zip(&selection_weights) {
            *out = f64::from(*weight);
        }
        let baseline = WeightedIndex::new(&selection_weights).map_or_else(
            |_| {
                scene_scores
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(0, |(i, _)| i)
            },
            |d| d.sample(&mut rng.clone()),
        );
        temporal.mix(&mut weights[..candidates.len()], baseline, |i| {
            Some(candidates[i].log2())
        });
        for (out, weight) in selection_weights.iter_mut().zip(weights) {
            *out = weight as f32;
        }
    }

    #[cfg(feature = "research")]
    let mut sampled = false;
    let chosen_idx = if selection_weights
        .iter()
        .any(|weight| *weight > 0.0 && weight.is_finite())
    {
        if let Ok(dist) = WeightedIndex::new(&selection_weights) {
            #[cfg(feature = "research")]
            {
                sampled = true;
            }
            dist.sample(rng)
        } else {
            selection_weights
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(idx, _)| idx)
                .unwrap_or(0)
        }
    } else {
        scene_scores
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(idx, _)| idx)
            .unwrap_or(0)
    };

    #[cfg(feature = "research")]
    if !sampled && let Some(temporal) = _relations.temporal.filter(|u| u.active()) {
        let last = candidates.len() - 1;
        let selected = last
            - temporal.choose_scored(candidates.len(), last - chosen_idx, |i| {
                (
                    Some(candidates[last - i].log2()),
                    None,
                    f64::from(scene_scores[last - i]),
                    false,
                )
            });
        return Some(candidates[selected]);
    }
    Some(candidates[chosen_idx])
}

impl Community {
    fn random_respawn_frequency<R: Rng + Clone>(
        &mut self,
        population: &RuntimePopulationState,
        landscape: &Landscape,
        rng: &mut R,
        member_idx: usize,
    ) -> f32 {
        if let Some(strategy) = population.strategy.as_ref() {
            let linear_idx = member_idx % population.spawn_count_hint.max(1);
            self.resolve_strategy_frequency(
                strategy,
                landscape,
                rng,
                &[],
                (linear_idx, population.spawn_count_hint.max(1)),
                super::frequency::SpawnCondition::new(Some(&population.template.control), false),
            )
            .max(MIN_FREQ_HZ)
        } else {
            population
                .template
                .control
                .pitch
                .freq
                .clamp(MIN_FREQ_HZ, MAX_FREQ_HZ)
        }
    }

    fn peak_biased_respawn_candidate<R: Rng + Clone>(
        &mut self,
        population: &RuntimePopulationState,
        selected_parent: Option<ParentCandidate>,
        landscape: &Landscape,
        rng: &mut R,
        member_idx: usize,
        config: RespawnPeakBiasConfig,
    ) -> Option<(f32, Option<u64>, Option<u32>)> {
        // A settle Placement bounds where replacements are drawn; founders keep their own range.
        let (min_hz, max_hz) = population
            .respawn_settle_strategy
            .as_ref()
            .or(population.strategy.as_ref())
            .map(SpawnStrategy::freq_range_hz)
            .unwrap_or_else(|| landscape.acoustic.space.voice_pitch_bounds());
        let lo = min_hz.clamp(MIN_FREQ_HZ, MAX_FREQ_HZ);
        let hi = max_hz.clamp(lo, MAX_FREQ_HZ);
        let candidate_count = RESPAWN_CANDIDATE_COUNT;
        let (candidate_bins, has_clear_peak) = if config.min_separation_cents > 0.0 {
            let min_cents = config.min_separation_cents;
            let (weights, peaks) = peak_bias_weights_and_peaks(landscape, lo, hi, candidate_count);
            // Filter extracted peaks before truncation and exclude ranked-bin backfill so
            // bins adjacent to an occupied peak do not enter the clear-peak tier.
            let clear_peaks: Vec<usize> = peaks
                .iter()
                .copied()
                .filter(|&bin| {
                    let freq = landscape.acoustic.space.centers_hz[bin].clamp(lo, hi);
                    self.is_clear_of_living_voices(freq, min_cents)
                })
                .take(candidate_count)
                .collect();
            if !clear_peaks.is_empty() {
                (clear_peaks, true)
            } else {
                (
                    fill_and_truncate_candidate_bins(peaks, &weights, candidate_count),
                    false,
                )
            }
        } else {
            (
                peak_bias_candidate_bins(landscape, lo, hi, candidate_count),
                false,
            )
        };

        let fallback_freq = selected_parent
            .map(|parent| parent.freq_hz.clamp(lo, hi))
            .unwrap_or_else(|| {
                self.random_respawn_frequency(population, landscape, rng, member_idx)
            });

        let chosen_freq = if candidate_bins.is_empty() {
            fallback_freq
        } else {
            let scene_exp = if config.scene_score_exponent.is_finite() {
                config.scene_score_exponent.max(0.0)
            } else {
                0.35
            };
            let parent_freq_hz = selected_parent
                .map(|parent| parent.freq_hz.max(MIN_FREQ_HZ))
                .filter(|freq_hz| freq_hz.is_finite() && *freq_hz > 0.0);
            let mut centers = [0.0; RESPAWN_CANDIDATE_COUNT];
            for (idx, &bin) in candidate_bins.iter().enumerate() {
                centers[idx] = landscape.acoustic.space.centers_hz[bin].clamp(lo, hi);
            }
            let mut scene_weights = Vec::with_capacity(candidate_bins.len());
            let mut final_weights = Vec::with_capacity(candidate_bins.len());
            for (&bin_idx, &center_hz) in candidate_bins.iter().zip(&centers) {
                let mut scene_weight =
                    landscape.acoustic.consonance_field_score_eff[bin_idx].max(0.0);
                if scene_exp > 0.0 {
                    scene_weight = scene_weight.powf(scene_exp);
                }
                scene_weights.push(scene_weight);

                let mut final_weight = scene_weight;
                if let Some(parent_freq_hz) = parent_freq_hz {
                    let delta_st = 12.0 * (center_hz / parent_freq_hz).log2();
                    final_weight *= peak_bias_gaussian_weight(delta_st, config.proposal_sigma_st);
                    if peak_bias_same_band(parent_freq_hz, center_hz, config.same_band_window_cents)
                    {
                        final_weight *= config.same_band_discount.clamp(0.0, 1.0);
                    }
                    if peak_bias_parent_octave(
                        parent_freq_hz,
                        center_hz,
                        config.octave_window_cents,
                    ) {
                        final_weight *= config.octave_discount.clamp(0.0, 1.0);
                    }
                }
                final_weights.push(final_weight.max(0.0));
            }

            if final_weights
                .iter()
                .all(|weight| !weight.is_finite() || *weight <= 0.0)
            {
                final_weights.clone_from(&scene_weights);
            }

            let temporal = self.prepare_spawn_relations(
                landscape,
                SpawnCondition::new(Some(&population.template.control), true),
                || (lo * hi).sqrt(),
            );
            #[cfg(feature = "research")]
            if temporal {
                self.mix_spawn_weights(&centers[..candidate_bins.len()], &mut final_weights, rng);
            }

            let chosen_idx = if let Ok(dist) = WeightedIndex::new(&final_weights) {
                dist.sample(rng)
            } else {
                let baseline = scene_weights
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(idx, _)| idx)
                    .unwrap_or(0);
                self.research.spawn_choice(temporal).choose_spawn_candidate(
                    &centers[..candidate_bins.len()],
                    baseline,
                    |i| f64::from(final_weights[i]),
                )
            };
            let center_hz = centers[chosen_idx];
            let min_cents = config.min_separation_cents;
            peak_bias_local_search_frequency(
                landscape,
                center_hz,
                lo,
                hi,
                config,
                self.research.spawn_choice(temporal),
                |freq| !has_clear_peak || self.is_clear_of_living_voices(freq, min_cents),
            )
        };
        let chosen_freq = if config.min_separation_cents > 0.0 {
            self.spaced_birth_frequency(landscape, chosen_freq, lo, hi, config.min_separation_cents)
        } else {
            chosen_freq
        };
        let chosen_freq = self
            .tuned_by_ear(&population.template.control, landscape, chosen_freq)
            .map(|hz| hz.clamp(lo, hi))
            .filter(|&hz| self.is_clear_of_living_voices(hz, config.min_separation_cents))
            .unwrap_or(chosen_freq);

        if let Some(min_c_level) = population.respawn_min_c_level
            && landscape.evaluate_pitch_level(chosen_freq) < min_c_level
        {
            return None;
        }

        let (parent_id, parent_gen) = match selected_parent {
            Some(parent) => (Some(parent.id), Some(parent.generation)),
            None => (None, None),
        };
        Some((chosen_freq, parent_id, parent_gen))
    }

    fn is_clear_of_living_voices(&self, freq_hz: f32, min_cents: f32) -> bool {
        if !freq_hz.is_finite() || freq_hz <= 0.0 {
            return false;
        }
        self.voices
            .iter()
            .filter(|v| v.is_alive())
            .filter_map(Self::habitat_base_hz)
            .filter(|hz| hz.is_finite() && *hz > 0.0)
            .all(|living_hz| (1200.0 * (freq_hz / living_hz).log2()).abs() + 1e-6 >= min_cents)
    }

    /// Nearest frequency on a 0.05-semitone grid within 1.5 semitones that keeps a
    /// replacement at least `min_cents` from every living habitat voice when possible. When both `+step` and
    /// `-step` are clear, move to the side with the higher Consonance Field score.
    fn spaced_birth_frequency(
        &self,
        landscape: &Landscape,
        freq_hz: f32,
        lo: f32,
        hi: f32,
        min_cents: f32,
    ) -> f32 {
        if (lo..=hi).contains(&freq_hz) && self.is_clear_of_living_voices(freq_hz, min_cents) {
            return freq_hz;
        }
        for step in 1..=30i32 {
            let delta = step as f32 * 0.05 / 12.0;
            let up = freq_hz * delta.exp2();
            let down = freq_hz * (-delta).exp2();
            let up_ok = (lo..=hi).contains(&up) && self.is_clear_of_living_voices(up, min_cents);
            let down_ok =
                (lo..=hi).contains(&down) && self.is_clear_of_living_voices(down, min_cents);
            match (up_ok, down_ok) {
                (true, false) => return up,
                (false, true) => return down,
                (true, true) => {
                    let su = landscape.evaluate_pitch_score(up);
                    let sd = landscape.evaluate_pitch_score(down);
                    let pick_up = match (su.is_finite(), sd.is_finite()) {
                        (true, true) => su > sd || (su == sd && self.spawn_counter & 1 == 0),
                        (true, false) => true,
                        (false, true) => false,
                        (false, false) => self.spawn_counter & 1 == 0,
                    };
                    return if pick_up { up } else { down };
                }
                (false, false) => {}
            }
        }
        freq_hz
    }

    fn pick_respawn_candidate<R: Rng + Clone>(
        &mut self,
        population_id: u64,
        population: &RuntimePopulationState,
        alive_by_population: &BTreeMap<u64, Vec<ParentCandidate>>,
        landscape: &Landscape,
        rng: &mut R,
        member_idx: usize,
    ) -> Option<(f32, Option<u64>, Option<u32>)> {
        let landscape = landscape.at_site(population.template.control.body.site_id);
        if let RespawnPolicy::PeakBiased { config } = population.respawn_policy {
            let pool = alive_by_population
                .get(&population_id)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let selected_parent = if pool.is_empty() {
                None
            } else {
                Some(pool[weighted_parent_select(pool, rng)])
            };
            return self.peak_biased_respawn_candidate(
                population,
                selected_parent,
                landscape,
                rng,
                member_idx,
                config,
            );
        }

        let candidate_count = RESPAWN_CANDIDATE_COUNT;

        // Step 1: Select parent ONCE before candidate generation
        let selected_parent: Option<ParentCandidate> = match population.respawn_policy {
            RespawnPolicy::None => return None,
            RespawnPolicy::Random => None,
            RespawnPolicy::Hereditary { .. } => {
                let pool = alive_by_population
                    .get(&population_id)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                if pool.is_empty() {
                    None
                } else {
                    Some(pool[weighted_parent_select(pool, rng)])
                }
            }
            RespawnPolicy::PeakBiased { .. } => unreachable!("handled above"),
        };

        // Step 2: Generate candidates (all share same parent lineage)
        let mut candidates = Vec::with_capacity(candidate_count);
        for idx in 0..candidate_count {
            let freq = match (idx, population.respawn_settle_strategy.as_ref()) {
                (1.., Some(strategy)) => self
                    .resolve_strategy_frequency(
                        strategy,
                        landscape,
                        rng,
                        &[],
                        (member_idx + idx, candidate_count),
                        super::frequency::SpawnCondition::new(
                            Some(&population.template.control),
                            false,
                        ),
                    )
                    .max(MIN_FREQ_HZ),
                _ => match population.respawn_policy {
                    RespawnPolicy::None => return None,
                    RespawnPolicy::Random => {
                        self.random_respawn_frequency(population, landscape, rng, member_idx + idx)
                    }
                    RespawnPolicy::Hereditary { sigma_oct } => {
                        if let Some(ref parent) = selected_parent {
                            let parent_log2 = parent.freq_hz.max(MIN_FREQ_HZ).log2();
                            let noise = Self::normal_sample(rng) * sigma_oct.max(0.0);
                            let child_log2 = parent_log2 + noise;
                            let (min_hz, max_hz) = population
                                .strategy
                                .as_ref()
                                .map(SpawnStrategy::freq_range_hz)
                                .unwrap_or_else(|| landscape.acoustic.space.voice_pitch_bounds());
                            let lo = min_hz.clamp(MIN_FREQ_HZ, MAX_FREQ_HZ);
                            let hi = max_hz.clamp(lo, MAX_FREQ_HZ);
                            2.0f32.powf(child_log2).clamp(lo, hi)
                        } else {
                            self.random_respawn_frequency(
                                population,
                                landscape,
                                rng,
                                member_idx + idx,
                            )
                        }
                    }
                    RespawnPolicy::PeakBiased { .. } => unreachable!("handled above"),
                },
            };
            candidates.push(freq);
        }

        let temporal = self.prepare_spawn_relations(
            landscape,
            SpawnCondition::new(Some(&population.template.control), true),
            || {
                let lo = candidates.iter().copied().fold(f32::INFINITY, f32::min);
                let hi = candidates.iter().copied().fold(0., f32::max);
                (lo * hi).sqrt()
            },
        );
        let chosen_freq = match population.respawn_policy {
            RespawnPolicy::Random => choose_candidate_by_scene_score(
                landscape,
                &candidates,
                rng,
                self.research.spawn_choice(temporal),
            )?,
            _ => {
                let baseline = candidates
                    .iter()
                    .enumerate()
                    .max_by(|a, b| {
                        landscape
                            .evaluate_pitch_level(*a.1)
                            .partial_cmp(&landscape.evaluate_pitch_level(*b.1))
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })?
                    .0;
                let selected = self.research.spawn_choice(temporal).choose_spawn_candidate(
                    &candidates,
                    baseline,
                    |i| f64::from(landscape.evaluate_pitch_level(candidates[i])),
                );
                candidates[selected]
            }
        };

        if let Some(min_c_level) = population.respawn_min_c_level
            && landscape.evaluate_pitch_level(chosen_freq) < min_c_level
        {
            return None;
        }

        // All candidates share same parent lineage
        let (parent_id, parent_gen) = match selected_parent {
            Some(p) => (Some(p.id), Some(p.generation)),
            None => (None, None),
        };
        Some((chosen_freq, parent_id, parent_gen))
    }

    fn next_pending_entry(&self) -> Option<usize> {
        self.pending_entries
            .iter()
            .position(|entry| entry.from_frame <= self.current_frame)
    }

    pub(super) fn respawn_on_new_deaths(&mut self, scenario_finished: bool, landscape: &Landscape) {
        if scenario_finished || self.abort_requested {
            return;
        }

        let mut new_death = false;
        for voice in &self.voices {
            if voice.is_alive() {
                self.death_observed.remove(&voice.id());
            } else if !self.death_observed.contains(&voice.id()) {
                new_death = true;
            }
        }
        // When the scene declares harmonic_rhythm, one replacement enters per shared
        // opportunity, after hearing the previous one; the others wait.
        let shared_tick = self.harmonic_ticks.last().copied();
        let entry_due =
            self.harmonic_rhythm && shared_tick.is_some() && shared_tick != self.shared_entry_tick;
        if entry_due {
            self.shared_entry_tick = shared_tick;
        }
        // Without harmonic_rhythm, deaths are replaced at once and one refused seat may
        // try again per hop.
        let admits_waiting = entry_due || !self.harmonic_rhythm;
        if !new_death && !(admits_waiting && self.next_pending_entry().is_some()) {
            return;
        }

        let mut statuses = Vec::with_capacity(self.voices.len());
        let mut alive_by_population: BTreeMap<u64, Vec<ParentCandidate>> = BTreeMap::new();
        for voice in &self.voices {
            let alive = voice.is_alive();
            let population_id = voice.metadata.population_id;
            let id = voice.id();
            statuses.push((id, population_id, alive));
            if alive {
                let energy = voice.life.parent_energy();
                alive_by_population
                    .entry(population_id)
                    .or_default()
                    .push(ParentCandidate {
                        id,
                        freq_hz: voice.body.base_freq_hz().clamp(MIN_FREQ_HZ, MAX_FREQ_HZ),
                        energy,
                        generation: voice.metadata.generation,
                    });
            }
        }

        let mut dead_candidates = Vec::new();
        for (id, population_id, alive) in statuses {
            if alive {
                self.death_observed.remove(&id);
                continue;
            }
            if self.death_observed.insert(id) {
                dead_candidates.push((id, population_id));
            }
        }

        let mut projected_alive: BTreeMap<u64, usize> = alive_by_population
            .iter()
            .map(|(population_id, members)| (*population_id, members.len()))
            .collect();

        let mut entering: Vec<u64> = dead_candidates
            .iter()
            .map(|&(_, population_id)| population_id)
            .collect();
        if self.harmonic_rhythm {
            self.pending_entries
                .extend(entering.drain(..).map(|population_id| PendingEntry {
                    population_id,
                    from_frame: 0,
                }));
        }
        if admits_waiting && let Some(index) = self.next_pending_entry() {
            entering.extend(
                self.pending_entries
                    .remove(index)
                    .map(|entry| entry.population_id),
            );
        }
        for population_id in entering {
            let Some(population) = self.populations.get(&population_id).cloned() else {
                continue;
            };
            if population.released {
                continue;
            }
            let alive_count = projected_alive.get(&population_id).copied().unwrap_or(0);
            if alive_count >= population.respawn_capacity {
                continue;
            }

            let member_idx = population.next_member_idx;
            let spawn_seq = self.spawn_counter;
            self.spawn_counter = self.spawn_counter.wrapping_add(1);
            let seed = self.spawn_seed(population_id, 1, spawn_seq);
            let mut rng = SmallRng::seed_from_u64(seed);

            let Some((freq_hz, parent_id, parent_generation)) = self.pick_respawn_candidate(
                population_id,
                &population,
                &alive_by_population,
                landscape,
                &mut rng,
                member_idx,
            ) else {
                // The field offered no acceptable position. The seat stays open.
                if !matches!(population.respawn_policy, RespawnPolicy::None) {
                    let wait = (RESPAWN_RETRY_SEC * self.time.fs / self.time.hop as f32).ceil();
                    self.pending_entries.push_back(PendingEntry {
                        population_id,
                        from_frame: self.current_frame.saturating_add(wait as u64),
                    });
                }
                continue;
            };

            #[cfg(feature = "research")]
            if !self.harmonic_spawn_allowed(landscape, &population.template.control, freq_hz) {
                continue;
            }

            let id = self.allocate_runtime_id();
            self.spawn_one(
                SpawnParams {
                    id,
                    population_id,
                    member_idx,
                    resolved_freq_hz: freq_hz,
                    parent_id,
                    parent_generation,
                    reason: SpawnReason::Respawn,
                    spacing_met: match population.respawn_policy {
                        RespawnPolicy::PeakBiased { config }
                            if self.auto_observe.is_some() && config.min_separation_cents > 0.0 =>
                        {
                            Some(
                                self.is_clear_of_living_voices(
                                    freq_hz,
                                    config.min_separation_cents,
                                ),
                            )
                        }
                        _ => None,
                    },
                },
                &population.template,
                landscape,
            );

            if let Some(state) = self.populations.get_mut(&population_id) {
                state.next_member_idx = state.next_member_idx.saturating_add(1);
            }
            *projected_alive.entry(population_id).or_default() += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{
        depletion_spawn_spec_with_freq, force_dead, peak_bias_landscape, runtime_landscape,
        spawn_spec_with_freq, step_population, sustain_spawn_spec_with_freq, test_pop,
    };
    use super::*;
    use crate::core::log2space::Log2Space;
    use crate::scenario::Action;
    use crate::scenario::control::{ControlUpdate, PitchMode};

    #[test]
    fn respawn_none_keeps_current_behavior() {
        let mut pop = test_pop();
        pop.set_seed(7);
        let landscape = runtime_landscape();
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 7,
                ids: vec![1].into(),
                spec: depletion_spawn_spec_with_freq(220.0, 0.02),
                strategy: None,
            },
            &landscape,
        );

        for frame in 0..300 {
            step_population(&mut pop, frame, 0.01, &landscape);
            if pop.voices.is_empty() {
                break;
            }
        }

        assert!(pop.voices.is_empty());
    }

    #[test]
    fn respawn_random_maintains_population() {
        let mut pop = test_pop();
        pop.set_seed(11);
        let landscape = runtime_landscape();
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 8,
                ids: vec![10].into(),
                spec: depletion_spawn_spec_with_freq(220.0, 0.02),
                strategy: None,
            },
            &landscape,
        );
        pop.apply_action(
            Action::SetRespawnPolicy {
                population_id: 8,
                policy: RespawnPolicy::Random,
                settle_strategy: None,
                capacity: 1,
                min_c_level: None,
                background_death_rate_per_sec: 0.0,
            },
            &landscape,
        );

        let mut saw_respawned = false;
        for frame in 0..300 {
            step_population(&mut pop, frame, 0.01, &landscape);
            if pop.voices.iter().any(|a| a.id() != 10) {
                saw_respawned = true;
                break;
            }
        }

        assert!(saw_respawned, "expected at least one respawned member");
        assert!(
            !pop.voices.is_empty(),
            "population should not collapse with random respawn"
        );
    }

    #[test]
    fn respawn_capacity_limits_living_members() {
        let mut pop = test_pop();
        pop.set_seed(12);
        let landscape = runtime_landscape();
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 82,
                ids: vec![820, 821].into(),
                spec: sustain_spawn_spec_with_freq(220.0),
                strategy: None,
            },
            &landscape,
        );
        pop.apply_action(
            Action::SetRespawnPolicy {
                population_id: 82,
                policy: RespawnPolicy::Random,
                settle_strategy: None,
                capacity: 1,
                min_c_level: None,
                background_death_rate_per_sec: 0.0,
            },
            &landscape,
        );

        force_dead(&mut pop, 820);
        pop.cleanup_dead(0, 0.01, false, &landscape);

        assert_eq!(pop.voices.len(), 1);
        assert_eq!(pop.voices[0].id(), 821);
    }

    #[test]
    fn background_turnover_replaces_member_via_respawn() {
        let mut pop = test_pop();
        pop.set_seed(61);
        let landscape = runtime_landscape();
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 81,
                ids: vec![810].into(),
                spec: sustain_spawn_spec_with_freq(220.0),
                strategy: None,
            },
            &landscape,
        );
        pop.apply_action(
            Action::SetRespawnPolicy {
                population_id: 81,
                policy: RespawnPolicy::Random,
                settle_strategy: None,
                capacity: 1,
                min_c_level: None,
                background_death_rate_per_sec: 10_000.0,
            },
            &landscape,
        );

        step_population(&mut pop, 0, 0.01, &landscape);

        assert_eq!(
            pop.voices.len(),
            1,
            "respawn should preserve population size"
        );
        assert_ne!(
            pop.voices[0].id(),
            810,
            "background turnover should replace the member"
        );
    }

    #[test]
    fn respawn_hereditary_maintains_population() {
        let mut pop = test_pop();
        pop.set_seed(13);
        let landscape = runtime_landscape();
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 9,
                ids: vec![20].into(),
                spec: depletion_spawn_spec_with_freq(330.0, 0.02),
                strategy: None,
            },
            &landscape,
        );
        pop.apply_action(
            Action::SetRespawnPolicy {
                population_id: 9,
                policy: RespawnPolicy::Hereditary { sigma_oct: 0.01 },
                settle_strategy: None,
                capacity: 1,
                min_c_level: None,
                background_death_rate_per_sec: 0.0,
            },
            &landscape,
        );

        let mut saw_respawned = false;
        for frame in 0..300 {
            step_population(&mut pop, frame, 0.01, &landscape);
            if pop.voices.iter().any(|a| a.id() != 20) {
                saw_respawned = true;
                break;
            }
        }

        assert!(saw_respawned, "expected at least one respawned member");
        assert!(
            !pop.voices.is_empty(),
            "population should not collapse with hereditary respawn"
        );
    }

    #[test]
    fn hereditary_respawn_without_strategy_uses_parent_pitch_regression() {
        let mut pop = test_pop();
        pop.set_seed(31);
        let landscape = runtime_landscape();

        let mut spec = depletion_spawn_spec_with_freq(220.0, 0.02);
        spec.control.pitch.mode = PitchMode::Lock;
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 90,
                ids: vec![900, 901].into(),
                spec,
                strategy: None,
            },
            &landscape,
        );
        pop.apply_action(
            Action::SetRespawnPolicy {
                population_id: 90,
                policy: RespawnPolicy::Hereditary { sigma_oct: 0.002 },
                settle_strategy: None,
                capacity: 2,
                min_c_level: None,
                background_death_rate_per_sec: 0.0,
            },
            &landscape,
        );

        let parent_target_hz: f32 = 440.0;
        if let Some(parent) = pop.voices.iter_mut().find(|v| v.id() == 901) {
            parent.force_set_pitch_log2(parent_target_hz.log2());
        }
        force_dead(&mut pop, 900);
        pop.cleanup_dead(0, 0.01, false, &landscape);

        let child = pop
            .voices
            .iter()
            .find(|v| v.id() != 901)
            .expect("child exists");
        let child_log2 = child.body.base_freq_hz().log2();
        let parent_log2 = parent_target_hz.log2();
        let spec_log2 = 220.0f32.log2();
        let to_parent = (child_log2 - parent_log2).abs();
        let to_spec = (child_log2 - spec_log2).abs();
        assert!(to_parent < 0.05, "child should be close to live parent");
        assert!(
            to_parent < to_spec,
            "regression: child should follow parent, not template frequency"
        );
    }

    #[test]
    fn release_reaches_respawned_members() {
        let mut pop = test_pop();
        pop.set_seed(17);
        let landscape = runtime_landscape();
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 10,
                ids: vec![30].into(),
                spec: depletion_spawn_spec_with_freq(220.0, 0.02),
                strategy: None,
            },
            &landscape,
        );
        pop.apply_action(
            Action::SetRespawnPolicy {
                population_id: 10,
                policy: RespawnPolicy::Random,
                settle_strategy: None,
                capacity: 1,
                min_c_level: None,
                background_death_rate_per_sec: 0.0,
            },
            &landscape,
        );

        let mut respawned_id = None;
        for frame in 0..300 {
            step_population(&mut pop, frame, 0.01, &landscape);
            if let Some(id) = pop
                .voices
                .iter()
                .find(|v| v.metadata.population_id == 10 && v.id() != 30)
                .map(|v| v.id())
            {
                respawned_id = Some(id);
                break;
            }
        }
        let respawned_id = respawned_id.expect("respawned member should exist");

        pop.apply_action(
            Action::ReleasePopulation {
                population_id: 10,
                fade_sec: 0.05,
            },
            &landscape,
        );

        let respawned = pop
            .voices
            .iter()
            .find(|v| v.id() == respawned_id)
            .expect("respawned member");
        assert!(respawned.release.remove_pending);
    }

    #[test]
    fn live_update_reaches_respawned_members() {
        let mut pop = test_pop();
        pop.set_seed(23);
        let landscape = runtime_landscape();
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 11,
                ids: vec![40].into(),
                spec: depletion_spawn_spec_with_freq(220.0, 0.02),
                strategy: None,
            },
            &landscape,
        );
        pop.apply_action(
            Action::SetRespawnPolicy {
                population_id: 11,
                policy: RespawnPolicy::Random,
                settle_strategy: None,
                capacity: 1,
                min_c_level: None,
                background_death_rate_per_sec: 0.0,
            },
            &landscape,
        );

        let mut respawned_id = None;
        for frame in 0..300 {
            step_population(&mut pop, frame, 0.01, &landscape);
            if let Some(id) = pop
                .voices
                .iter()
                .find(|v| v.metadata.population_id == 11 && v.id() != 40)
                .map(|v| v.id())
            {
                respawned_id = Some(id);
                break;
            }
        }
        let respawned_id = respawned_id.expect("respawned member should exist");

        pop.apply_action(
            Action::UpdatePopulation {
                population_id: 11,
                patch: ControlUpdate {
                    amp: Some(0.17),
                    ..ControlUpdate::default()
                },
            },
            &landscape,
        );

        let respawned = pop
            .voices
            .iter()
            .find(|v| v.id() == respawned_id)
            .expect("respawned member");
        assert!((respawned.effective_control.body.amp - 0.17).abs() <= 1e-6);
    }

    #[test]
    fn live_landscape_weight_update_is_inherited_by_respawn() {
        let mut pop = test_pop();
        pop.set_seed(41);
        let landscape = runtime_landscape();
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 91,
                ids: vec![910, 911].into(),
                spec: depletion_spawn_spec_with_freq(220.0, 0.02),
                strategy: None,
            },
            &landscape,
        );
        pop.apply_action(
            Action::SetRespawnPolicy {
                population_id: 91,
                policy: RespawnPolicy::Random,
                settle_strategy: None,
                capacity: 2,
                min_c_level: None,
                background_death_rate_per_sec: 0.0,
            },
            &landscape,
        );
        pop.apply_action(
            Action::UpdatePopulation {
                population_id: 91,
                patch: ControlUpdate {
                    landscape_weight: Some(0.73),
                    ..ControlUpdate::default()
                },
            },
            &landscape,
        );

        for member in pop.voices.iter().filter(|v| v.metadata.population_id == 91) {
            assert!((member.effective_control.pitch.landscape_weight - 0.73).abs() <= 1e-6);
        }

        force_dead(&mut pop, 910);
        pop.cleanup_dead(0, 0.01, false, &landscape);

        let child = pop
            .voices
            .iter()
            .find(|v| v.id() != 911)
            .expect("child exists");
        assert!((child.effective_control.pitch.landscape_weight - 0.73).abs() <= 1e-6);
    }

    #[test]
    fn release_disables_future_respawns() {
        let mut pop = test_pop();
        pop.set_seed(47);
        let landscape = runtime_landscape();
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 92,
                ids: vec![920].into(),
                spec: depletion_spawn_spec_with_freq(220.0, 0.02),
                strategy: None,
            },
            &landscape,
        );
        pop.apply_action(
            Action::SetRespawnPolicy {
                population_id: 92,
                policy: RespawnPolicy::Random,
                settle_strategy: None,
                capacity: 1,
                min_c_level: None,
                background_death_rate_per_sec: 0.0,
            },
            &landscape,
        );
        pop.apply_action(
            Action::ReleasePopulation {
                population_id: 92,
                fade_sec: 0.01,
            },
            &landscape,
        );

        let mut saw_new_id = false;
        for frame in 0..400 {
            step_population(&mut pop, frame, 0.01, &landscape);
            if pop.voices.iter().any(|v| v.id() != 920) {
                saw_new_id = true;
                break;
            }
            if pop.voices.is_empty() {
                break;
            }
        }

        assert!(!saw_new_id, "release must disable future respawns");
        assert!(
            pop.voices.is_empty(),
            "released population should drain without repopulation"
        );
    }

    #[test]
    fn hereditary_respawn_child_stays_near_parent() {
        let mut pop = test_pop();
        pop.set_seed(29);
        let landscape = runtime_landscape();

        let mut spec = spawn_spec_with_freq(220.0);
        spec.control.pitch.mode = PitchMode::Lock;
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 12,
                ids: vec![100, 101].into(),
                spec,
                strategy: Some(SpawnStrategy::Linear {
                    start_freq: 220.0,
                    end_freq: 330.0,
                }),
            },
            &landscape,
        );
        pop.apply_action(
            Action::SetRespawnPolicy {
                population_id: 12,
                policy: RespawnPolicy::Hereditary { sigma_oct: 0.005 },
                settle_strategy: None,
                capacity: 2,
                min_c_level: None,
                background_death_rate_per_sec: 0.0,
            },
            &landscape,
        );

        let parent_freq = pop
            .voices
            .iter()
            .find(|v| v.id() == 101)
            .map(|v| v.body.base_freq_hz())
            .expect("parent exists");

        if let Some(dying) = pop.voices.iter_mut().find(|v| v.id() == 100) {
            dying.release.gain = 0.0;
            dying.release.pending = true;
        }
        pop.cleanup_dead(0, 0.01, false, &landscape);

        let child = pop
            .voices
            .iter()
            .find(|v| v.id() != 101)
            .expect("child exists");
        let delta_oct = (child.body.base_freq_hz().log2() - parent_freq.log2()).abs();
        assert!(
            delta_oct < 0.05,
            "child should stay near parent in log2 space"
        );
    }

    #[test]
    fn peak_biased_respawn_prefers_parent_nearby_peak_family() {
        let mut pop = test_pop();
        pop.set_seed(59);
        let landscape = peak_bias_landscape();

        let mut spec = spawn_spec_with_freq(220.0);
        spec.control.pitch.mode = PitchMode::Lock;
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 13,
                ids: vec![130, 131].into(),
                spec,
                strategy: Some(SpawnStrategy::Linear {
                    start_freq: 250.0,
                    end_freq: 700.0,
                }),
            },
            &landscape,
        );
        pop.apply_action(
            Action::SetRespawnPolicy {
                population_id: 13,
                policy: RespawnPolicy::PeakBiased {
                    config: RespawnPeakBiasConfig::default(),
                },
                settle_strategy: None,
                capacity: 8,
                min_c_level: None,
                background_death_rate_per_sec: 0.0,
            },
            &landscape,
        );

        if let Some(parent) = pop.voices.iter_mut().find(|v| v.id() == 131) {
            parent.force_set_pitch_log2(300.0f32.log2());
        }
        force_dead(&mut pop, 130);
        pop.cleanup_dead(0, 0.01, false, &landscape);

        let child = pop
            .voices
            .iter()
            .find(|v| v.id() != 131)
            .expect("child exists");
        let child_freq = child.body.base_freq_hz();
        let near_parent_peak = (child_freq.log2() - 330.0f32.log2()).abs();
        let far_peak = (child_freq.log2() - 660.0f32.log2()).abs();
        assert!(
            near_parent_peak < far_peak,
            "child should stay closer to the parent-aligned peak family"
        );
    }

    #[test]
    fn random_respawn_selection_uses_weighted_scene_scores() {
        let mut landscape = Landscape::new(Log2Space::new(220.0, 880.0, 96));
        let candidate_bins = [12usize, 36usize, 60usize];
        let candidate_freqs = candidate_bins.map(|idx| landscape.acoustic.space.centers_hz[idx]);
        let candidate_scores = [0.0f32, 0.5, 2.0];

        for (bin_idx, score) in candidate_bins.into_iter().zip(candidate_scores) {
            landscape.acoustic.consonance_field_score[bin_idx] = score;
            landscape.acoustic.consonance_field_level[bin_idx] = score.clamp(0.0, 1.0);
            landscape.acoustic.consonance_field_score_eff[bin_idx] = score;
            landscape.acoustic.consonance_field_level_eff[bin_idx] = score.clamp(0.0, 1.0);
        }

        let mut rng = rand::rngs::SmallRng::seed_from_u64(20260331);
        let mut counts = [0usize; 3];
        for _ in 0..4096 {
            let chosen = choose_candidate_by_scene_score(
                &landscape,
                &candidate_freqs,
                &mut rng,
                RelationChoice::default(),
            )
            .expect("candidate should be selected");
            let idx = candidate_freqs
                .iter()
                .position(|freq_hz| (*freq_hz - chosen).abs() <= 1e-6)
                .expect("chosen candidate should come from the candidate list");
            counts[idx] += 1;
        }

        assert_eq!(
            counts[0], 0,
            "zero-score candidates should not be sampled when positive weights exist"
        );
        assert!(
            counts[1] > 0,
            "lower-score positive candidates should remain reachable"
        );
        assert!(
            counts[2] > counts[1],
            "higher scene scores should win more often than lower ones"
        );
    }

    #[test]
    fn terrain_respawn_keeps_selection_rng_lineage_and_thresholds() {
        let mut pop = test_pop();
        let mut landscape = peak_bias_landscape();
        landscape.acoustic.consonance_density_mass_eff.fill(0.5);
        let mut spec = spawn_spec_with_freq(220.0);
        spec.control.body.method = crate::scenario::control::BodyMethod::Harmonic;
        spec.control.body.timbre.spread = 0.0;
        spec.control.body.timbre.unison = 1;
        spec.control.body.timbre.motion = 0.9;
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 1,
                ids: vec![1].into(),
                spec,
                strategy: None,
            },
            &landscape,
        );
        let mut population = pop.populations[&1].clone();
        population.strategy = Some(SpawnStrategy::Field {
            target: crate::scenario::FieldTarget::Consonance,
            sampling: crate::scenario::FieldSampling::Density,
            min_freq: 220.0,
            max_freq: 880.0,
            min_dist_erb: 0.0,
            tension: 0.0,
        });
        let parents = BTreeMap::from([(
            1,
            vec![ParentCandidate {
                id: 17,
                freq_hz: 330.0,
                energy: 1.0,
                generation: 3,
            }],
        )]);
        population.respawn_policy = RespawnPolicy::Random;
        let mut rng = SmallRng::seed_from_u64(83);
        let mut expected_rng = rng.clone();
        assert_eq!(RESPAWN_CANDIDATE_COUNT, 16);
        let proposals: Vec<f32> = (0..16)
            .map(|i| pop.random_respawn_frequency(&population, &landscape, &mut expected_rng, i))
            .collect();
        let expected = choose_candidate_by_scene_score(
            &landscape,
            &proposals,
            &mut expected_rng,
            RelationChoice::default(),
        )
        .unwrap();
        assert_eq!(
            pop.pick_respawn_candidate(1, &population, &parents, &landscape, &mut rng, 0),
            Some((expected, None, None))
        );
        assert_eq!(rng.next_u64(), expected_rng.next_u64());

        for policy in [
            RespawnPolicy::Hereditary { sigma_oct: 0.1 },
            RespawnPolicy::PeakBiased {
                config: RespawnPeakBiasConfig::default(),
            },
        ] {
            population.respawn_policy = policy;
            for seed in 0..32 {
                let (frequency, parent, generation) = pop
                    .pick_respawn_candidate(
                        1,
                        &population,
                        &parents,
                        &landscape,
                        &mut SmallRng::seed_from_u64(seed),
                        0,
                    )
                    .unwrap();
                assert!((220.0..=880.0).contains(&frequency));
                assert_eq!((parent, generation), (Some(17), Some(3)));
            }
        }
        landscape.acoustic.consonance_field_level_eff.fill(0.25);
        population.respawn_min_c_level = Some(0.5);
        for policy in [
            RespawnPolicy::Random,
            RespawnPolicy::Hereditary { sigma_oct: 0.1 },
            RespawnPolicy::PeakBiased {
                config: RespawnPeakBiasConfig::default(),
            },
        ] {
            population.respawn_policy = policy;
            assert!(
                pop.pick_respawn_candidate(
                    1,
                    &population,
                    &parents,
                    &landscape,
                    &mut SmallRng::seed_from_u64(83),
                    0
                )
                .is_none()
            );
        }
    }
    #[test]
    fn respawn_spacing_keeps_replacements_apart_from_living_voices() {
        // One field peak, already occupied by the only living voice.
        let space = crate::core::log2space::production_space(48000).unwrap();
        let bin = space.centers_hz.iter().position(|&hz| hz >= 220.0).unwrap();
        let living_hz = space.centers_hz[bin];
        let mut landscape = Landscape::new(space);
        landscape.acoustic.consonance_density_mass_eff.fill(1.0);
        landscape.acoustic.consonance_field_score_eff.fill(0.0);
        landscape.acoustic.consonance_field_score_eff[bin] = 1.0;
        let mut pop = test_pop();
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 1,
                ids: vec![1].into(),
                spec: spawn_spec_with_freq(living_hz),
                strategy: None,
            },
            &landscape,
        );
        let mut population = pop.populations[&1].clone();
        let parents = BTreeMap::from([(
            1,
            vec![ParentCandidate {
                id: 1,
                freq_hz: living_hz,
                energy: 1.0,
                generation: 0,
            }],
        )]);
        let mut cents_from_living = |min_separation_cents: f32, seed: u64| {
            population.respawn_policy = RespawnPolicy::PeakBiased {
                config: RespawnPeakBiasConfig {
                    min_separation_cents,
                    ..RespawnPeakBiasConfig::default()
                },
            };
            let freq = pop
                .pick_respawn_candidate(
                    1,
                    &population,
                    &parents,
                    &landscape,
                    &mut SmallRng::seed_from_u64(seed),
                    0,
                )
                .unwrap()
                .0;
            (1200.0 * (freq / living_hz).log2()).abs()
        };
        assert!((0..16).all(|seed| cents_from_living(0.0, seed) < 5.0));
        for seed in 0..16 {
            let cents = cents_from_living(10.0, seed);
            assert!((9.99..15.01).contains(&cents), "cents {cents}");
        }
        pop.prepare_substep_snapshot(true);
        assert_eq!(pop.advance_scratch.freq_snapshot.len(), 1);
        pop.voices[0].effective_control.body.routing.to_habitat = false;
        pop.prepare_substep_snapshot(true);
        assert!(pop.advance_scratch.freq_snapshot.is_empty());
        assert_eq!(
            pop.spaced_birth_frequency(&landscape, living_hz, 100.0, 880.0, 10.0),
            living_hz
        );
    }

    #[test]
    fn harmonic_rhythm_admits_one_replacement_per_shared_opportunity() {
        let mut pop = test_pop();
        pop.set_seed(11);
        pop.harmonic_rhythm = true;
        let landscape = runtime_landscape();
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 8,
                ids: vec![10, 11].into(),
                spec: spawn_spec_with_freq(220.0),
                strategy: None,
            },
            &landscape,
        );
        pop.apply_action(
            Action::SetRespawnPolicy {
                population_id: 8,
                policy: RespawnPolicy::Random,
                settle_strategy: None,
                capacity: 2,
                min_c_level: None,
                background_death_rate_per_sec: 0.0,
            },
            &landscape,
        );
        force_dead(&mut pop, 10);
        force_dead(&mut pop, 11);
        let mut entered = std::collections::BTreeSet::new();
        let mut step = |pop: &mut Community, frame: u64, ticks: &[u64]| {
            pop.harmonic_ticks.clear();
            pop.harmonic_ticks.extend_from_slice(ticks);
            step_population(pop, frame, 0.01, &landscape);
            entered.extend(pop.voices.iter().map(|v| v.id()).filter(|id| *id > 11));
            entered.len()
        };
        // Both founders are gone, but nobody enters without a shared opportunity.
        for frame in 0..20 {
            assert_eq!(step(&mut pop, frame, &[]), 0);
        }
        assert_eq!(pop.pending_entries.len(), 2);
        assert_eq!(step(&mut pop, 20, &[1]), 1);
        assert_eq!(step(&mut pop, 21, &[1]), 1, "one entry per opportunity");
        assert_eq!(step(&mut pop, 22, &[]), 1);
        assert_eq!(step(&mut pop, 23, &[2]), 2);
        assert!(pop.pending_entries.is_empty());
    }

    #[test]
    fn refused_replacement_keeps_its_seat_and_tries_again() {
        for harmonic_rhythm in [false, true] {
            let mut pop = test_pop();
            pop.set_seed(11);
            pop.harmonic_rhythm = harmonic_rhythm;
            let landscape = runtime_landscape();
            pop.apply_action(
                Action::Spawn {
                    origin: None,
                    population_id: 8,
                    ids: vec![10, 11].into(),
                    spec: spawn_spec_with_freq(220.0),
                    strategy: None,
                },
                &landscape,
            );
            pop.apply_action(
                Action::SetRespawnPolicy {
                    population_id: 8,
                    policy: RespawnPolicy::Random,
                    settle_strategy: None,
                    capacity: 2,
                    min_c_level: Some(1.0),
                    background_death_rate_per_sec: 0.0,
                },
                &landscape,
            );
            force_dead(&mut pop, 10);
            force_dead(&mut pop, 11);
            let per_sec = pop.time.fs as u64 / pop.time.hop as u64;
            let mut frame = 0;
            let mut run = |pop: &mut Community, seconds: u64| {
                for _ in 0..seconds * per_sec {
                    pop.harmonic_ticks.clear();
                    pop.harmonic_ticks.push(frame);
                    step_population(pop, frame, 0.01, &landscape);
                    frame += 1;
                }
                pop.voices.iter().filter(|voice| voice.is_alive()).count()
            };
            let before = pop.spawn_counter;
            assert_eq!(run(&mut pop, 9), 0, "no position reaches the level");
            assert_eq!(pop.pending_entries.len(), 2, "both seats stay open");
            let attempts = pop.spawn_counter - before;
            assert!((4..=10).contains(&attempts), "attempts {attempts}");

            // The field becomes acceptable: both seats fill, and no more than both.
            pop.populations.get_mut(&8).unwrap().respawn_min_c_level = None;
            assert_eq!(run(&mut pop, 5), 2);
            assert!(pop.pending_entries.is_empty());
        }
    }

    #[test]
    fn births_choose_their_pitch_in_the_field_of_their_own_site() {
        use crate::scenario::{FieldSampling, FieldTarget};
        let peak_at = |hz: f32| {
            let mut landscape = peak_bias_landscape();
            let acoustic = &mut landscape.acoustic;
            for (idx, center) in acoustic.space.centers_log2.iter().enumerate() {
                let cents = 1200.0 * (center - hz.log2());
                let score = (-(cents / 60.0).powi(2)).exp();
                acoustic.consonance_field_score[idx] = score;
                acoustic.consonance_field_level[idx] = score;
                acoustic.consonance_field_score_eff[idx] = score;
                acoustic.consonance_field_level_eff[idx] = score;
            }
            landscape
        };
        let peaks = [300.0, 600.0];
        let mut landscape = peak_at(400.0);
        landscape.ecology.sites = (0..)
            .zip(peaks)
            .map(|(site, hz)| (site, std::sync::Arc::new(peak_at(hz))))
            .collect();
        for policy in [
            RespawnPolicy::Random,
            RespawnPolicy::Hereditary { sigma_oct: 0.02 },
            RespawnPolicy::PeakBiased {
                config: RespawnPeakBiasConfig::default(),
            },
        ] {
            let mut pop = test_pop();
            pop.set_seed(5);
            for (site, hz) in (0u32..).zip(peaks) {
                let population_id = u64::from(site) + 1;
                let mut spec = spawn_spec_with_freq(220.0);
                spec.control.pitch.mode = PitchMode::Lock;
                spec.control.body.site_id = site;
                pop.apply_action(
                    Action::Spawn {
                        origin: None,
                        population_id,
                        ids: vec![population_id].into(),
                        spec,
                        strategy: Some(SpawnStrategy::Field {
                            target: FieldTarget::Consonance,
                            sampling: FieldSampling::Peak,
                            min_freq: 220.0,
                            max_freq: 880.0,
                            min_dist_erb: 0.0,
                            tension: 0.0,
                        }),
                    },
                    &landscape,
                );
                pop.apply_action(
                    Action::SetRespawnPolicy {
                        population_id,
                        policy,
                        settle_strategy: None,
                        capacity: 1,
                        min_c_level: Some(0.2),
                        background_death_rate_per_sec: 0.0,
                    },
                    &landscape,
                );
                let founder = pop.voices.last().unwrap();
                let cents = 1200.0 * (founder.body.base_freq_hz() / hz).log2();
                assert!(cents.abs() < 100.0, "{policy:?} site {site} born {cents}");
                force_dead(&mut pop, population_id);
            }
            pop.cleanup_dead(0, 0.01, false, &landscape);
            assert_eq!(pop.voices.len(), 2, "{policy:?}");
            for voice in &pop.voices {
                let hz = peaks[voice.metadata.population_id as usize - 1];
                let cents = 1200.0 * (voice.body.base_freq_hz() / hz).log2();
                assert!(cents.abs() < 100.0, "{policy:?} replaced {cents}");
            }
        }
    }

    #[test]
    fn hr2_respawn_keeps_policy_specific_ranges() {
        let space = crate::core::log2space::production_space(48000).unwrap();
        let mut landscape = Landscape::new(space.clone());
        landscape.acoustic.consonance_density_mass_eff.fill(1.0);
        landscape.acoustic.consonance_field_score_eff.fill(1.0);
        let mut pop = test_pop();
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
        let mut population = pop.populations[&1].clone();
        let mut rng = SmallRng::seed_from_u64(21);
        population.respawn_policy = RespawnPolicy::Random;
        let candidate = pop
            .pick_respawn_candidate(1, &population, &BTreeMap::new(), &landscape, &mut rng, 0)
            .unwrap()
            .0;
        let (lo, hi) = space.voice_pitch_bounds();
        assert!((lo..=hi).contains(&candidate));
        population.strategy = Some(SpawnStrategy::Field {
            target: crate::scenario::FieldTarget::Consonance,
            sampling: crate::scenario::FieldSampling::Density,
            min_freq: 3000.0,
            max_freq: 11000.0,
            min_dist_erb: 0.0,
            tension: 0.0,
        });
        population.respawn_policy = RespawnPolicy::Hereditary { sigma_oct: 0.0 };
        let parents = BTreeMap::from([(
            1,
            vec![ParentCandidate {
                id: 17,
                freq_hz: 10000.0,
                energy: 1.0,
                generation: 3,
            }],
        )]);
        let candidate = pop
            .pick_respawn_candidate(1, &population, &parents, &landscape, &mut rng, 0)
            .unwrap()
            .0;
        assert_eq!(candidate, 10000.0_f32.log2().exp2());
        population.strategy = None;
        let candidate = pop
            .pick_respawn_candidate(1, &population, &parents, &landscape, &mut rng, 0)
            .unwrap()
            .0;
        assert_eq!(candidate, 8000.0);
        for (i, &hz) in space.centers_hz.iter().enumerate() {
            landscape.acoustic.consonance_field_score_eff[i] =
                if hz > 8000.0 { 1000.0 } else { 1.0 };
        }
        let bins = peak_bias_candidate_bins(&landscape, 3000.0, 11000.0, 16);
        assert!(!bins.is_empty());
        assert!(bins.iter().all(|&i| space.centers_hz[i] <= 8000.0));
        let config = RespawnPeakBiasConfig::default();
        let local = peak_bias_local_search_frequency(
            &landscape,
            10000.0,
            3000.0,
            11000.0,
            config,
            RelationChoice::default(),
            |_| true,
        );
        assert_eq!(local, 10000.0);
    }

    #[test]
    fn peak_biased_respawn_draws_within_the_settle_range() {
        let space = crate::core::log2space::production_space(48000).unwrap();
        let mut landscape = Landscape::new(space.clone());
        landscape.acoustic.consonance_density_mass_eff.fill(1.0);
        for (i, &hz) in space.centers_hz.iter().enumerate() {
            landscape.acoustic.consonance_field_score_eff[i] =
                if hz > 1000.0 { 1000.0 } else { 1.0 };
        }
        let mut pop = test_pop();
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
        let mut population = pop.populations[&1].clone();
        population.respawn_policy = RespawnPolicy::PeakBiased {
            config: RespawnPeakBiasConfig::default(),
        };
        population.respawn_settle_strategy = Some(SpawnStrategy::Linear {
            start_freq: 200.0,
            end_freq: 400.0,
        });
        let mut rng = SmallRng::seed_from_u64(5);
        for _ in 0..8 {
            let candidate = pop
                .pick_respawn_candidate(1, &population, &BTreeMap::new(), &landscape, &mut rng, 0)
                .unwrap()
                .0;
            assert!((200.0..=400.0).contains(&candidate), "{candidate}");
        }
    }

    #[test]
    fn respawn_spacing_prefers_unoccupied_peaks_over_displacing_an_occupied_peak() {
        let space = crate::core::log2space::production_space(48000).unwrap();
        let occupied_bin = space.centers_hz.iter().position(|&hz| hz >= 220.0).unwrap();
        let free_bin = space.centers_hz.iter().position(|&hz| hz >= 330.0).unwrap();
        let occupied_hz = space.centers_hz[occupied_bin];
        let free_hz = space.centers_hz[free_bin];
        let mut landscape = Landscape::new(space);
        landscape.acoustic.consonance_density_mass_eff.fill(1.0);
        landscape.acoustic.consonance_field_score_eff.fill(0.0);
        landscape.acoustic.consonance_field_score_eff[occupied_bin] = 1.0;
        landscape.acoustic.consonance_field_score_eff[free_bin] = 0.6;
        let mut pop = test_pop();
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 1,
                ids: vec![1].into(),
                spec: spawn_spec_with_freq(occupied_hz),
                strategy: None,
            },
            &landscape,
        );
        let mut population = pop.populations[&1].clone();
        population.respawn_policy = RespawnPolicy::PeakBiased {
            config: RespawnPeakBiasConfig {
                min_separation_cents: 10.0,
                ..RespawnPeakBiasConfig::default()
            },
        };
        for seed in 0..16 {
            let freq = pop
                .pick_respawn_candidate(
                    1,
                    &population,
                    &BTreeMap::new(),
                    &landscape,
                    &mut SmallRng::seed_from_u64(seed),
                    0,
                )
                .unwrap()
                .0;
            let cents_from_free = (1200.0 * (freq / free_hz).log2()).abs();
            assert!(
                cents_from_free < 1.0,
                "seed {seed}: expected unoccupied peak {free_hz} Hz, got {freq} Hz ({cents_from_free} c away)"
            );
        }
    }

    #[test]
    fn respawn_spacing_prefers_any_extracted_clear_peak_over_displacement() {
        let space = crate::core::log2space::production_space(48000).unwrap();
        let start_bin = space.centers_hz.iter().position(|&hz| hz >= 110.0).unwrap();
        // 16 strong occupied peaks + 1 clear rank-17 extracted peak within the 2*16 pool.
        let strong_bins: Vec<usize> = (0..RESPAWN_CANDIDATE_COUNT)
            .map(|i| start_bin + i * 16)
            .collect();
        let clear_bin = start_bin + RESPAWN_CANDIDATE_COUNT * 16;
        let clear_hz = space.centers_hz[clear_bin];

        let mut landscape = Landscape::new(space);
        landscape.acoustic.consonance_density_mass_eff.fill(1.0);
        landscape.acoustic.consonance_field_score_eff.fill(0.0);
        for (i, &bin) in strong_bins.iter().enumerate() {
            landscape.acoustic.consonance_field_score_eff[bin] = 1.0 - 0.01 * i as f32;
        }
        landscape.acoustic.consonance_field_score_eff[clear_bin] = 0.2;

        let mut pop = test_pop();
        for (i, &bin) in strong_bins.iter().enumerate() {
            let hz = landscape.acoustic.space.centers_hz[bin];
            pop.apply_action(
                Action::Spawn {
                    origin: None,
                    population_id: (i + 1) as u64,
                    ids: vec![(i + 1) as u64].into(),
                    spec: spawn_spec_with_freq(hz),
                    strategy: None,
                },
                &landscape,
            );
        }
        let mut population = pop.populations[&1].clone();
        population.respawn_policy = RespawnPolicy::PeakBiased {
            config: RespawnPeakBiasConfig {
                min_separation_cents: 10.0,
                ..RespawnPeakBiasConfig::default()
            },
        };
        for seed in 0..16 {
            let freq = pop
                .pick_respawn_candidate(
                    1,
                    &population,
                    &BTreeMap::new(),
                    &landscape,
                    &mut SmallRng::seed_from_u64(seed),
                    0,
                )
                .unwrap()
                .0;
            let cents_from_clear = (1200.0 * (freq / clear_hz).log2()).abs();
            assert!(
                cents_from_clear < 1.0,
                "seed {seed}: expected clear rank-17 peak {clear_hz} Hz, got {freq} Hz ({cents_from_clear} c away)"
            );
        }
    }

    #[test]
    fn respawn_spacing_excludes_backfill_bins_from_clear_peak_tier() {
        let space = crate::core::log2space::production_space(48000).unwrap();
        let peak_bin = space.centers_hz.iter().position(|&hz| hz >= 220.0).unwrap();
        let peak_hz = space.centers_hz[peak_bin];
        let mut landscape = Landscape::new(space);
        landscape.acoustic.consonance_density_mass_eff.fill(1.0);
        landscape.acoustic.consonance_field_score_eff.fill(0.0);
        // Single extracted peak at `peak_bin` (occupied); all other positive bins are non-peak
        // shoulders. At min_separation_cents=20, only `peak_bin + 2` (+25c) is clear of the
        // living voice. If backfill bins entered the clear tier, every seed would pick +25c;
        // excluding backfill sends the choice through fallback displacement to the higher-scoring
        // flat side (< -19c).
        landscape.acoustic.consonance_field_score_eff[peak_bin] = 1.0;
        landscape.acoustic.consonance_field_score_eff[peak_bin - 1] = 0.8;
        landscape.acoustic.consonance_field_score_eff[peak_bin + 1] = 0.6;
        landscape.acoustic.consonance_field_score_eff[peak_bin + 2] = 0.001;

        let mut pop = test_pop();
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 1,
                ids: vec![1].into(),
                spec: spawn_spec_with_freq(peak_hz),
                strategy: None,
            },
            &landscape,
        );
        let mut population = pop.populations[&1].clone();
        population.respawn_policy = RespawnPolicy::PeakBiased {
            config: RespawnPeakBiasConfig {
                min_separation_cents: 20.0,
                ..RespawnPeakBiasConfig::default()
            },
        };
        for seed in 0..16 {
            let freq = pop
                .pick_respawn_candidate(
                    1,
                    &population,
                    &BTreeMap::new(),
                    &landscape,
                    &mut SmallRng::seed_from_u64(seed),
                    0,
                )
                .unwrap()
                .0;
            let delta_cents = 1200.0 * (freq / peak_hz).log2();
            assert!(
                delta_cents < -19.0,
                "seed {seed}: backfill bin +25c should not enter clear tier; expected flat-side fallback (< -19c), got {delta_cents} c"
            );
        }
    }

    #[test]
    fn spaced_birth_fallback_prefers_higher_scoring_side_and_balances_ties() {
        let space = crate::core::log2space::production_space(48000).unwrap();
        let bin = space.centers_hz.iter().position(|&hz| hz >= 220.0).unwrap();
        let living_hz = space.centers_hz[bin];
        let mut landscape = Landscape::new(space);
        landscape.acoustic.consonance_density_mass_eff.fill(1.0);
        landscape.acoustic.consonance_field_score_eff.fill(0.0);
        landscape.acoustic.consonance_field_score_eff[bin] = 1.0;
        landscape.acoustic.consonance_field_score_eff[bin - 1] = 0.8;
        landscape.acoustic.consonance_field_score_eff[bin + 1] = 0.2;

        let mut pop = test_pop();
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 1,
                ids: vec![1].into(),
                spec: spawn_spec_with_freq(living_hz),
                strategy: None,
            },
            &landscape,
        );
        let chosen = pop.spaced_birth_frequency(&landscape, living_hz, 68.0, 824.0, 10.0);
        assert!(
            chosen < living_hz,
            "expected higher-scoring flat side, got {chosen} vs {living_hz}"
        );

        landscape.acoustic.consonance_field_score_eff[bin - 1] = 0.5;
        landscape.acoustic.consonance_field_score_eff[bin + 1] = 0.5;
        pop.spawn_counter = 0;
        let even = pop.spaced_birth_frequency(&landscape, living_hz, 68.0, 824.0, 10.0);
        pop.spawn_counter = 1;
        let odd = pop.spaced_birth_frequency(&landscape, living_hz, 68.0, 824.0, 10.0);
        assert!(
            even > living_hz && odd < living_hz,
            "even={even}, odd={odd}, living={living_hz}"
        );
    }

    #[test]
    fn a_consonance_birth_lands_on_the_ratio_beside_the_pitch_bin() {
        // One field peak, at the bin nearest a fifth above a sounding harmonic Voice.
        let space = crate::core::log2space::production_space(48000).unwrap();
        let fifth = 237.0f32 * 1.5;
        let bin = (0..space.n_bins())
            .min_by(|&a, &b| {
                let off = |i: usize| (space.centers_hz[i] / fifth).log2().abs();
                off(a).total_cmp(&off(b))
            })
            .unwrap();
        let grid_hz = space.centers_hz[bin];
        let mut landscape = Landscape::new(space);
        for scan in [
            &mut landscape.acoustic.consonance_field_score_eff,
            &mut landscape.acoustic.consonance_field_level_eff,
        ] {
            scan.fill(0.0);
            scan[bin] = 1.0;
        }
        let mut pop = test_pop();
        let mut spec = spawn_spec_with_freq(237.0);
        spec.control.body.method = crate::scenario::control::BodyMethod::Harmonic;
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 1,
                ids: vec![1].into(),
                spec: spec.clone(),
                strategy: None,
            },
            &landscape,
        );
        pop.apply_action(
            Action::SetRespawnPolicy {
                population_id: 1,
                policy: RespawnPolicy::PeakBiased {
                    config: RespawnPeakBiasConfig::default(),
                },
                settle_strategy: None,
                capacity: 1,
                min_c_level: None,
                background_death_rate_per_sec: 0.0,
            },
            &landscape,
        );
        let field = |target| SpawnStrategy::Field {
            target,
            sampling: crate::scenario::FieldSampling::Peak,
            min_freq: 300.0,
            // A simple ratio at the very edge of the range, as in `consonance(root)`.
            max_freq: fifth,
            min_dist_erb: 0.0,
            tension: 0.0,
        };
        let mut births = || {
            let population = pop.populations[&1].clone();
            let mut rng = SmallRng::seed_from_u64(5);
            let respawned = pop
                .pick_respawn_candidate(1, &population, &BTreeMap::new(), &landscape, &mut rng, 0)
                .unwrap()
                .0;
            let mut place = |target| {
                pop.resolve_strategy_frequency(
                    &field(target),
                    &landscape,
                    &mut rng,
                    &[],
                    (0, 1),
                    SpawnCondition::new(Some(&spec.control), false),
                )
            };
            let placed = place(crate::scenario::FieldTarget::Consonance);
            let uniform = place(crate::scenario::FieldTarget::Uniform);
            // Sound lasting a third of a second, heard after the first round of births.
            let pcm: Vec<f32> = (0..16_000)
                .map(|i| {
                    let phase = std::f64::consts::TAU * 237.0 * f64::from(i) / 48_000.0;
                    (1..=6)
                        .map(|k| (phase * f64::from(k)).sin() / f64::from(k))
                        .sum::<f64>() as f32
                        * 0.03
                })
                .collect();
            pop.recent_sound.hear(&pcm);
            (respawned, placed, uniform, rng.random::<u64>())
        };
        let cents = |hz: f32| (1200.0 * (hz / fifth).log2()).abs();
        // Before anything sounds, the grid decides.
        let silent = births();
        assert!((1200.0 * (silent.0 / grid_hz).log2()).abs() < 0.01);
        assert!(cents(silent.0) > 1.0 && cents(silent.1) > 0.5);
        let heard = births();
        assert!(cents(heard.0) < 0.1, "respawned {}", heard.0);
        assert!(cents(heard.1) < 0.1, "placed {}", heard.1);
        // A placement that ignores the field stays where it was drawn, and tuning draws nothing.
        assert_eq!((silent.2.to_bits(), silent.3), (heard.2.to_bits(), heard.3));
    }

    #[test]
    fn respawn_spacing_zero_preserves_frequency_and_rng_consumption() {
        let space = crate::core::log2space::production_space(48000).unwrap();
        let b1 = space.centers_hz.iter().position(|&hz| hz >= 220.0).unwrap();
        let b2 = space.centers_hz.iter().position(|&hz| hz >= 330.0).unwrap();
        let mut landscape = Landscape::new(space.clone());
        landscape.acoustic.consonance_density_mass_eff.fill(1.0);
        landscape.acoustic.consonance_field_score_eff.fill(0.0);
        landscape.acoustic.consonance_field_score_eff[b1] = 1.0;
        landscape.acoustic.consonance_field_score_eff[b2] = 0.5;

        let mut pop = test_pop();
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 1,
                ids: vec![1].into(),
                spec: spawn_spec_with_freq(space.centers_hz[b1]),
                strategy: None,
            },
            &landscape,
        );
        let mut population = pop.populations[&1].clone();
        let config = RespawnPeakBiasConfig {
            min_separation_cents: 0.0,
            ..RespawnPeakBiasConfig::default()
        };
        population.respawn_policy = RespawnPolicy::PeakBiased { config };
        let parents = BTreeMap::from([(
            1,
            vec![ParentCandidate {
                id: 1,
                freq_hz: space.centers_hz[b1],
                energy: 1.0,
                generation: 0,
            }],
        )]);

        let mut rng_actual = SmallRng::seed_from_u64(42);
        let actual = pop
            .pick_respawn_candidate(1, &population, &parents, &landscape, &mut rng_actual, 0)
            .unwrap()
            .0;

        // Reference draw consuming the exact same WeightedIndex path as the zero-spacing baseline.
        let mut rng_ref = SmallRng::seed_from_u64(42);
        let bins = peak_bias_candidate_bins(
            &landscape,
            MIN_FREQ_HZ,
            MAX_FREQ_HZ,
            RESPAWN_CANDIDATE_COUNT,
        );
        let _ = weighted_parent_select(&parents[&1], &mut rng_ref);
        let mut weights = Vec::with_capacity(bins.len());
        let parent_hz = space.centers_hz[b1];
        for &bin in &bins {
            let hz = space.centers_hz[bin];
            let mut w = landscape.acoustic.consonance_field_score_eff[bin]
                .max(0.0)
                .powf(config.scene_score_exponent);
            let delta_st = 12.0 * (hz / parent_hz).log2();
            w *= peak_bias_gaussian_weight(delta_st, config.proposal_sigma_st);
            if peak_bias_same_band(parent_hz, hz, config.same_band_window_cents) {
                w *= config.same_band_discount;
            }
            if peak_bias_parent_octave(parent_hz, hz, config.octave_window_cents) {
                w *= config.octave_discount;
            }
            weights.push(w.max(0.0));
        }
        let idx = WeightedIndex::new(&weights).unwrap().sample(&mut rng_ref);
        let expected = peak_bias_local_search_frequency(
            &landscape,
            space.centers_hz[bins[idx]],
            MIN_FREQ_HZ,
            MAX_FREQ_HZ,
            config,
            RelationChoice::default(),
            |_| true,
        );
        assert_eq!(actual.to_bits(), expected.to_bits());
        assert_eq!(rng_actual.next_u64(), rng_ref.next_u64());
    }

    #[test]
    fn is_clear_of_living_voices_handles_non_finite_and_invalid_frequencies() {
        let space = crate::core::log2space::production_space(48000).unwrap();
        let landscape = Landscape::new(space);
        let mut pop = test_pop();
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
        assert!(!pop.is_clear_of_living_voices(f32::NAN, 10.0));
        assert!(!pop.is_clear_of_living_voices(0.0, 10.0));
        assert!(!pop.is_clear_of_living_voices(220.0, 10.0));
        assert!(pop.is_clear_of_living_voices(330.0, 10.0));
        // A living voice with a non-finite base frequency must not mark every candidate occupied.
        pop.voices[0].body.set_pitch_log2(f32::NAN);
        assert!(pop.is_clear_of_living_voices(220.0, 10.0));
    }

    #[cfg(feature = "research")]
    #[test]
    fn local_search_with_harmonic_relations_respects_is_allowed_filter() {
        let space = crate::core::log2space::production_space(48000).unwrap();
        let (temporal_use, pitches) =
            crate::temporal_cognition::harmonic_relations::consumer::test_use(10.0, true);
        let preferred_hz = pitches[0].exp2();
        let center_hz = preferred_hz * (25.0_f32 / 1200.0).exp2();
        let mut landscape = Landscape::new(space);
        landscape.acoustic.consonance_field_score_eff.fill(0.5);
        let config = RespawnPeakBiasConfig {
            local_search_radius_st: 0.5,
            local_search_step_st: 0.05,
            ..RespawnPeakBiasConfig::default()
        };
        // Disallow a band around the relation-preferred frequency while leaving `center_hz` clear.
        let is_allowed = |freq: f32| (1200.0 * (freq / preferred_hz).log2()).abs() >= 10.0;
        let chosen = peak_bias_local_search_frequency(
            &landscape,
            center_hz,
            68.0,
            824.0,
            config,
            RelationChoice {
                temporal: Some(&temporal_use),
                current: None,
            },
            is_allowed,
        );
        assert!(
            is_allowed(chosen),
            "research choose_scored returned disallowed frequency {chosen} Hz (near {preferred_hz} Hz)"
        );
    }
}
