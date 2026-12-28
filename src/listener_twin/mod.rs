use crate::core::attack_listener::AttackListener;
use crate::core::float::{sanitize_nonnegative_finite, sanitize01};
use crate::core::landscape::Landscape;
use crate::core::log2space::Log2Space;
use crate::core::meter::{MeterNetwork, MeterShaping, MeterState};
use crate::core::roughness_kernel::erb_grid;
use crate::core::stream::dorsal::{DorsalMetrics, DorsalStream};
use crate::core::timebase::Tick;

mod contour;
mod prediction;
pub(crate) use contour::ContourEvent;
use contour::ContourObserver;

const ATTENTION_ATTACK_TAU_SEC: f32 = 0.04;
const ATTENTION_RELEASE_TAU_SEC: f32 = 0.18;
const AUDIBLE_EVIDENCE_EPS: f32 = 1e-7;
const NEUTRAL_STABILITY_LEVEL: f32 = 0.5;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ListenerState {
    pub(crate) prediction: crate::viewdata::ListenerPrediction,
    pub(crate) tonal_context: Option<f64>,
    pub(crate) tonal_context_end: Option<u64>,
    pub(crate) time_sec: f64,
    pub(crate) generated_frame_id: u64,
    pub(crate) analysis_frame_id: u64,
    pub(crate) analysis_lag_frames: u64,
    pub(crate) stability_level: f32,
    pub(crate) nearby_improvement_level: f32,
    pub(crate) static_pull_level: f32,
    pub(crate) attention_level: f32,
    pub(crate) beat_hz: f32,
    pub(crate) beat_phase: f32,
    pub(crate) beat_confidence: f32,
    pub(crate) subdivision_ratio: u8,
    pub(crate) subdivision_confidence: f32,
    pub(crate) measure_hz: f32,
    pub(crate) measure_ratio: u8,
    pub(crate) measure_confidence: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ListenerFastState {
    pub(crate) time_sec: f64,
    pub(crate) generated_frame_id: u64,
    pub(crate) attention_level: f32,
    pub(crate) attention_metrics: DorsalMetrics,
    /// Share of the loudness that is new, from 0 to 1.
    pub(crate) salience: f32,
    pub(crate) meter_state: MeterState,
    pub(crate) has_state: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ListenerTwinConfig {
    pub(crate) prediction_enabled: bool,
    pub(crate) reachable_cents: f32,
    pub(crate) movement_cost_per_oct: f32,
    pub(crate) gain_scale: f32,
}

impl Default for ListenerTwinConfig {
    fn default() -> Self {
        Self {
            prediction_enabled: true,
            reachable_cents: 220.0,
            movement_cost_per_oct: 0.45,
            gain_scale: 0.20,
        }
    }
}

pub(crate) struct ListenerTwin {
    config: ListenerTwinConfig,
    predictor: prediction::Predictor,
    audio_end: u64,
    audio_hop: usize,
    fast_stream: DorsalStream,
    attacks: AttackListener,
    meter: MeterNetwork,
    /// Research candidate that only observes. Nothing reads it but the report.
    #[cfg(feature = "research")]
    body: crate::core::body_meter::BodyMeter,
    #[cfg(feature = "research")]
    body_attack: bool,
    /// The latest attack whose size the body took in.
    #[cfg(feature = "research")]
    body_sized: Option<u64>,
    fast_state: ListenerFastState,
    sample_rate: f32,
    last_tick: Tick,
    erb_grid_key: Option<(u32, u32, u32, usize)>,
    erb_du_scan: Vec<f32>,
    mass_scan: Vec<f32>,
    component_mass_scan: Vec<f32>,
    component_peak_bin: Vec<usize>,
    contour: Option<ContourObserver>,
    pub(crate) spectral_history:
        Option<std::sync::Arc<crate::core::spectral_history::SpectralHistorySnapshot>>,
}

impl ListenerTwin {
    pub(crate) fn new(config: ListenerTwinConfig) -> Self {
        Self::with_sample_rate(48_000.0, config)
    }

    pub(crate) fn with_sample_rate(fs: f32, config: ListenerTwinConfig) -> Self {
        let fast_stream = DorsalStream::new(fs);
        Self {
            config,
            predictor: prediction::Predictor::default(),
            audio_end: 0,
            audio_hop: 0,
            fast_stream,
            attacks: AttackListener::new(fs as usize),
            meter: MeterNetwork::new(),
            #[cfg(feature = "research")]
            body: crate::core::body_meter::BodyMeter::new(
                fs as usize,
                crate::core::body_meter::Body::human(),
            ),
            #[cfg(feature = "research")]
            body_attack: false,
            #[cfg(feature = "research")]
            body_sized: None,
            fast_state: ListenerFastState::default(),
            sample_rate: fs,
            last_tick: 0,
            erb_grid_key: None,
            erb_du_scan: Vec::new(),
            mass_scan: Vec::new(),
            component_mass_scan: Vec::new(),
            component_peak_bin: Vec::new(),
            contour: None,
            spectral_history: None,
        }
    }

    /// The tempo range and the depth that the composer gives the modeled listener.
    pub(crate) fn set_meter_shaping(&mut self, shaping: MeterShaping) {
        self.meter.set_shaping(shaping);
    }

    /// Whether the latest hop brought an attack, and the parts of the listener's
    /// body from slow to fast.
    #[cfg(feature = "research")]
    pub(crate) fn body_state(&self) -> (bool, &[crate::core::body_meter::Moving]) {
        (self.body_attack, self.body.parts())
    }

    pub(crate) fn enable_contour_reporting(&mut self, fs: f32) -> bool {
        self.contour = ContourObserver::new(fs);
        self.contour.is_some()
    }

    pub(crate) fn observe_contour_audio(
        &mut self,
        start_sample: u64,
        audio: &[f32],
        emit: impl FnMut(ContourEvent),
    ) {
        if let Some(observer) = self.contour.as_mut() {
            observer.process(start_sample, audio, emit);
        }
    }

    pub(crate) fn observe_presentation_audio(
        &mut self,
        tick: Tick,
        generated_frame_id: u64,
        audio: &[f32],
    ) -> ListenerFastState {
        self.audio_hop = audio.len();
        self.audio_end = (generated_frame_id + 1) * audio.len() as u64;
        self.fast_stream.process(audio);
        let attention_metrics = self.fast_stream.last_metrics();
        let start = generated_frame_id * audio.len() as u64;
        self.attacks.process(start, audio);
        let heard = self.attacks.heard(audio.len());
        #[cfg(feature = "research")]
        {
            self.body_attack = heard.onset.fired;
            if heard.onset.fired {
                let at = start as f64 + f64::from(heard.onset.frac) * audio.len() as f64;
                self.body.observe(at.max(0.0).round() as u64);
            }
            if let Some((attack, size)) = self.attacks.sized()
                && self.body_sized.replace(attack) != Some(attack)
            {
                self.body.weigh_attack(attack, f64::from(size));
            }
            self.body.advance(start + audio.len() as u64);
        }
        let dt_sec = if self.fast_state.has_state {
            tick.saturating_sub(self.last_tick) as f32 / self.sample_rate
        } else {
            0.0
        };
        let attention_level = if self.fast_state.has_state {
            smooth_attention_level(self.fast_state.attention_level, heard.salience, dt_sec)
        } else {
            heard.salience
        };
        let meter_state = self
            .meter
            .process_at(start, audio.len(), self.sample_rate, Some(heard));
        self.last_tick = tick;
        self.fast_state = ListenerFastState {
            time_sec: tick as f64 / self.sample_rate as f64,
            generated_frame_id,
            attention_level,
            attention_metrics,
            salience: heard.salience,
            meter_state,
            has_state: true,
        };
        self.fast_state
    }

    pub(crate) fn observe_presentation_landscape(
        &mut self,
        time_sec: f64,
        generated_frame_id: u64,
        analysis_frame_id: u64,
        landscape: &Landscape,
    ) -> ListenerState {
        self.spectral_history = landscape.ecology.spectral_history.clone();
        let space = &landscape.acoustic.space;
        space.assert_scan_len_named(
            &landscape.acoustic.subjective_intensity,
            "subjective_intensity",
        );
        space.assert_scan_len_named(
            &landscape.acoustic.consonance_field_level_eff,
            "consonance_field_level_eff",
        );
        let key = (
            space.fmin.to_bits(),
            space.fmax.to_bits(),
            space.bins_per_oct,
            space.n_bins(),
        );
        if self.erb_grid_key != Some(key) {
            // The front end stores mass per ERB, so quadrature must use its grid widths.
            self.erb_du_scan = erb_grid(space).1;
            self.mass_scan.resize(space.n_bins(), 0.0);
            self.component_mass_scan.resize(space.n_bins(), 0.0);
            self.component_peak_bin.resize(space.n_bins(), usize::MAX);
            self.erb_grid_key = Some(key);
            self.predictor.configure(space.n_bins());
        }
        space.assert_scan_len_named(&self.erb_du_scan, "listener_erb_du_scan");
        let (stability_level, nearby_improvement_level, static_pull_level) =
            if has_audible_evidence(landscape, &self.erb_du_scan) {
                self.prepare_components(landscape);
                let stability_level =
                    weighted_stability_level(landscape, &self.component_mass_scan);
                let resolution_gain = weighted_resolution_gain(
                    landscape,
                    &self.component_mass_scan,
                    &self.component_peak_bin,
                    &self.config,
                );
                let nearby_improvement_level =
                    (resolution_gain / self.config.gain_scale.max(1e-6)).clamp(0.0, 1.0);
                let static_pull_level =
                    ((1.0 - stability_level) * nearby_improvement_level).clamp(0.0, 1.0);
                (stability_level, nearby_improvement_level, static_pull_level)
            } else {
                self.mass_scan.fill(0.0);
                self.component_mass_scan.fill(0.0);
                (NEUTRAL_STABILITY_LEVEL, 0.0, 0.0)
            };

        let tonal_context = landscape.ecology.listener_tonal_context();
        let prediction = if self.config.prediction_enabled {
            let peak = self
                .component_mass_scan
                .iter()
                .enumerate()
                .filter(|(_, mass)| **mass > 0.0)
                .max_by(|(i, a), (j, b)| a.total_cmp(b).then_with(|| j.cmp(i)))
                .map(|(i, _)| i);
            self.predictor.observe(
                (analysis_frame_id + 1) * self.audio_hop as u64,
                self.audio_end,
                self.audio_hop as u64,
                self.sample_rate,
                &self.mass_scan,
                peak,
                tonal_context,
                self.fast_state.meter_state,
            )
        } else {
            Default::default()
        };
        ListenerState {
            prediction,
            #[cfg(not(feature = "research"))]
            tonal_context: None,
            #[cfg(feature = "research")]
            tonal_context: landscape
                .ecology
                .research
                .tonal_context
                .as_ref()
                .and_then(|s| s.observed),
            #[cfg(not(feature = "research"))]
            tonal_context_end: None,
            #[cfg(feature = "research")]
            tonal_context_end: landscape
                .ecology
                .research
                .tonal_context
                .as_ref()
                .map(|s| s.end),
            time_sec,
            generated_frame_id,
            analysis_frame_id,
            analysis_lag_frames: generated_frame_id.saturating_sub(analysis_frame_id),
            stability_level,
            nearby_improvement_level,
            static_pull_level,
            attention_level: self.fast_state.attention_level,
            beat_hz: sanitize_nonnegative_finite(self.fast_state.meter_state.beat.freq_hz),
            beat_phase: self.fast_state.meter_state.beat.phase,
            beat_confidence: self.fast_state.meter_state.beat.confidence.clamp(0.0, 1.0),
            subdivision_ratio: self.fast_state.meter_state.subdivision_ratio,
            subdivision_confidence: self
                .fast_state
                .meter_state
                .subdivision
                .confidence
                .clamp(0.0, 1.0),
            measure_hz: sanitize_nonnegative_finite(self.fast_state.meter_state.measure.freq_hz),
            measure_ratio: self.fast_state.meter_state.measure_ratio,
            measure_confidence: self
                .fast_state
                .meter_state
                .measure
                .confidence
                .clamp(0.0, 1.0),
        }
    }

    #[cfg(test)]
    pub(crate) fn set_prediction_enabled(&mut self, enabled: bool) {
        self.config.prediction_enabled = enabled;
        if !enabled {
            self.predictor.gap();
        }
    }

    pub(crate) fn invalidate_prediction(&mut self) {
        self.predictor.gap();
    }

    fn prepare_components(&mut self, landscape: &Landscape) {
        let space = &landscape.acoustic.space;
        space.assert_scan_len_named(&self.mass_scan, "listener_mass_scan");
        space.assert_scan_len_named(&self.component_mass_scan, "listener_component_mass_scan");
        space.assert_scan_len_named(&self.component_peak_bin, "listener_component_peak_bins");
        group_components(
            &landscape.acoustic.subjective_intensity,
            &self.erb_du_scan,
            &mut self.mass_scan,
            &mut self.component_mass_scan,
            &mut self.component_peak_bin,
        );
    }
}

/// Bin mass is S6 density times ERB width; each bin's mass is summed into the
/// local maximum it ascends to, so a sounding component weighs as its total mass.
fn group_components(
    density: &[f32],
    erb_du: &[f32],
    mass_scan: &mut [f32],
    component_mass_scan: &mut [f32],
    component_peak_bin: &mut [usize],
) {
    for ((mass, &density), &du) in mass_scan.iter_mut().zip(density).zip(erb_du) {
        *mass = sanitize_nonnegative_finite(density * du);
    }
    component_mass_scan.fill(0.0);
    component_peak_bin.fill(usize::MAX);
    let n = mass_scan.len();
    let mut start = 0;
    while start < n {
        let mass = mass_scan[start];
        if mass == 0.0 {
            start += 1;
            continue;
        }
        let mut end = start + 1;
        while end < n && mass_scan[end] == mass {
            end += 1;
        }
        // Equal-mass plateaus ascend as a block. Higher neighbors win;
        // equal higher neighbors choose left; flat maxima use the left edge.
        let left = start > 0 && mass_scan[start - 1] > mass;
        let right = end < n && mass_scan[end] > mass;
        let next = if left && (!right || mass_scan[start - 1] >= mass_scan[end]) {
            start - 1
        } else if right {
            end
        } else {
            start
        };
        component_peak_bin[start..end].fill(next);
        start = end;
    }
    // Resolve the static ascent forest with path compression before summing.
    for i in 0..n {
        if mass_scan[i] == 0.0 {
            continue;
        }
        let mut peak = i;
        while component_peak_bin[peak] != peak {
            peak = component_peak_bin[peak];
        }
        let mut at = i;
        while component_peak_bin[at] != peak {
            let next = component_peak_bin[at];
            component_peak_bin[at] = peak;
            at = next;
        }
        component_mass_scan[peak] += mass_scan[i];
    }
}

/// Report-only view of a landscape's sensation: `harmonicity01` and `roughness01`
/// averaged over the sounding components, each weighted by the same component
/// mass as the listener's stability level and read at its peak bin. Valuation
/// weights do not enter. `None` without audible evidence. Allocates its scratch.
pub(crate) fn component_weighted_sensation(landscape: &Landscape) -> Option<(f32, f32)> {
    let space = &landscape.acoustic.space;
    space.assert_scan_len_named(
        &landscape.acoustic.subjective_intensity,
        "subjective_intensity",
    );
    space.assert_scan_len_named(&landscape.acoustic.harmonicity01, "harmonicity01");
    space.assert_scan_len_named(&landscape.acoustic.roughness01, "roughness01");
    let (_, erb_du) = erb_grid(space);
    if !has_audible_evidence(landscape, &erb_du) {
        return None;
    }
    let n = space.n_bins();
    let mut mass_scan = vec![0.0; n];
    let mut component_mass_scan = vec![0.0; n];
    let mut component_peak_bin = vec![usize::MAX; n];
    group_components(
        &landscape.acoustic.subjective_intensity,
        &erb_du,
        &mut mass_scan,
        &mut component_mass_scan,
        &mut component_peak_bin,
    );
    let (mut h, mut r, mut weight_sum) = (0.0f32, 0.0f32, 0.0f32);
    for ((&weight, &h01), &r01) in component_mass_scan
        .iter()
        .zip(&landscape.acoustic.harmonicity01)
        .zip(&landscape.acoustic.roughness01)
    {
        if weight <= 0.0 {
            continue;
        }
        h += weight * sanitize01(h01);
        r += weight * sanitize01(r01);
        weight_sum += weight;
    }
    (weight_sum > 0.0).then(|| (sanitize01(h / weight_sum), sanitize01(r / weight_sum)))
}

impl Default for ListenerTwin {
    fn default() -> Self {
        Self::new(ListenerTwinConfig::default())
    }
}

fn has_audible_evidence(landscape: &Landscape, erb_du: &[f32]) -> bool {
    landscape
        .acoustic
        .subjective_intensity
        .iter()
        .zip(erb_du)
        .map(|(&density, &du)| sanitize_nonnegative_finite(density * du))
        .sum::<f32>()
        > AUDIBLE_EVIDENCE_EPS
}

fn weighted_stability_level(landscape: &Landscape, component_mass_scan: &[f32]) -> f32 {
    landscape
        .acoustic
        .space
        .assert_scan_len_named(component_mass_scan, "listener_component_mass_scan");
    let mut sum = 0.0f32;
    let mut weight_sum = 0.0f32;
    for (&value, &weight) in landscape
        .acoustic
        .consonance_field_level_eff
        .iter()
        .zip(component_mass_scan)
    {
        if weight <= 0.0 {
            continue;
        }
        sum += weight * value.clamp(0.0, 1.0);
        weight_sum += weight;
    }
    if weight_sum > 0.0 {
        (sum / weight_sum).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn weighted_resolution_gain(
    landscape: &Landscape,
    component_mass_scan: &[f32],
    component_peak_bin: &[usize],
    config: &ListenerTwinConfig,
) -> f32 {
    landscape
        .acoustic
        .space
        .assert_scan_len_named(component_mass_scan, "listener_component_mass_scan");
    landscape
        .acoustic
        .space
        .assert_scan_len_named(component_peak_bin, "listener_component_peak_bins");
    let levels = &landscape.acoustic.consonance_field_level_eff;
    let window_bins = reachable_window_bins(&landscape.acoustic.space, config.reachable_cents);
    let mut gain_sum = 0.0f32;
    let mut weight_sum = 0.0f32;
    for (idx, &weight) in component_mass_scan.iter().enumerate() {
        if weight <= 0.0 {
            continue;
        }
        let current = levels[idx].clamp(0.0, 1.0);
        let lo = idx.saturating_sub(window_bins);
        let hi = (idx + window_bins + 1).min(levels.len());
        let mut best_gain = 0.0f32;
        for (offset, &candidate) in levels[lo..hi].iter().enumerate() {
            let target_idx = lo + offset;
            if component_peak_bin[target_idx] == idx {
                continue;
            }
            let dist_oct =
                target_idx.abs_diff(idx) as f32 / landscape.acoustic.space.bins_per_oct as f32;
            let movement_cost = config.movement_cost_per_oct.max(0.0) * dist_oct;
            let gain = candidate.clamp(0.0, 1.0) - current - movement_cost;
            if gain.is_finite() {
                best_gain = best_gain.max(gain);
            }
        }
        gain_sum += weight * best_gain.max(0.0);
        weight_sum += weight;
    }
    if weight_sum > 0.0 {
        gain_sum / weight_sum
    } else {
        0.0
    }
}

#[cfg(test)]
fn bin_weighted_stability_level(landscape: &Landscape, erb_du: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    let mut weight_sum = 0.0f32;
    for ((&value, &density), &du) in landscape
        .acoustic
        .consonance_field_level_eff
        .iter()
        .zip(&landscape.acoustic.subjective_intensity)
        .zip(erb_du)
    {
        let w = sanitize_nonnegative_finite(density * du);
        if w <= 0.0 {
            continue;
        }
        sum += w * value.clamp(0.0, 1.0);
        weight_sum += w;
    }

    if weight_sum > 0.0 {
        (sum / weight_sum).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[cfg(test)]
fn bin_weighted_resolution_gain(
    landscape: &Landscape,
    erb_du: &[f32],
    config: &ListenerTwinConfig,
) -> f32 {
    let levels = &landscape.acoustic.consonance_field_level_eff;
    let weights = &landscape.acoustic.subjective_intensity;

    let window_bins = reachable_window_bins(&landscape.acoustic.space, config.reachable_cents);
    let mut gain_sum = 0.0f32;
    let mut weight_sum = 0.0f32;

    for (idx, ((&level, &density), &du)) in
        levels.iter().zip(weights.iter()).zip(erb_du).enumerate()
    {
        let w = sanitize_nonnegative_finite(density * du);
        if w <= 0.0 {
            continue;
        }

        let current = level.clamp(0.0, 1.0);
        let lo = idx.saturating_sub(window_bins);
        let hi = (idx + window_bins + 1).min(levels.len());
        let mut best_gain = 0.0f32;

        for (offset, &candidate) in levels[lo..hi].iter().enumerate() {
            let target_idx = lo + offset;
            let dist_oct =
                target_idx.abs_diff(idx) as f32 / landscape.acoustic.space.bins_per_oct as f32;
            let movement_cost = config.movement_cost_per_oct.max(0.0) * dist_oct;
            let gain = candidate.clamp(0.0, 1.0) - current - movement_cost;
            if gain.is_finite() {
                best_gain = best_gain.max(gain);
            }
        }

        gain_sum += w * best_gain.max(0.0);
        weight_sum += w;
    }

    if weight_sum > 0.0 {
        gain_sum / weight_sum
    } else {
        0.0
    }
}

fn reachable_window_bins(space: &Log2Space, reachable_cents: f32) -> usize {
    let cents_per_bin = 1200.0 / space.bins_per_oct.max(1) as f32;
    (reachable_cents.max(0.0) / cents_per_bin).ceil().max(1.0) as usize
}

fn smooth_attention_level(prev: f32, target: f32, dt_sec: f32) -> f32 {
    if !dt_sec.is_finite() || dt_sec <= 0.0 {
        return target.clamp(0.0, 1.0);
    }
    let tau = if target > prev {
        ATTENTION_ATTACK_TAU_SEC
    } else {
        ATTENTION_RELEASE_TAU_SEC
    };
    let alpha = 1.0 - (-dt_sec / tau).exp();
    (prev + (target - prev) * alpha).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::landscape::Landscape;

    #[test]
    fn indefinite_listener_dt_preserves_one_hop_at_large_tick() {
        let fs = 48_000.0f32;
        let offset = 1u64 << 40;
        let hop = 512;
        let mut twin = ListenerTwin::with_sample_rate(fs, ListenerTwinConfig::default());
        let first = twin.observe_presentation_audio(offset, 0, &[0.0; 512]);
        let mut transient = [0.0; 512];
        transient[0] = 1.0;
        let state = twin.observe_presentation_audio(offset + hop, 1, &transient);
        let expected =
            smooth_attention_level(first.attention_level, state.salience, hop as f32 / fs);
        let mut ear = AttackListener::new(fs as usize);
        let mut reference = MeterNetwork::new();
        ear.process(0, &[0.0; 512]);
        reference.process_at(0, hop as usize, fs, Some(ear.heard(512)));
        ear.process(hop, &transient);
        let meter = reference.process_at(hop, hop as usize, fs, Some(ear.heard(512)));
        assert_eq!(
            serde_json::to_value(state.meter_state).unwrap(),
            serde_json::to_value(meter).unwrap()
        );
        assert_eq!(state.time_sec, (offset + hop) as f64 / fs as f64);
        assert!(expected > 0.0);
        assert_eq!(state.attention_level, expected);
    }

    fn test_landscape(default_level: f32, active: &[(usize, f32, f32)]) -> Landscape {
        test_landscape_with_space(Log2Space::new(100.0, 400.0, 12), default_level, active)
    }

    fn test_landscape_with_space(
        space: Log2Space,
        default_level: f32,
        active: &[(usize, f32, f32)],
    ) -> Landscape {
        let (_, du) = erb_grid(&space);
        let mut landscape = Landscape::new(space);
        landscape
            .acoustic
            .consonance_field_level
            .fill(default_level);
        landscape
            .acoustic
            .consonance_field_level_eff
            .fill(default_level);
        landscape
            .acoustic
            .consonance_field_score
            .fill(default_level);
        landscape.acoustic.subjective_intensity.fill(0.0);
        for &(idx, level, mass) in active {
            landscape.acoustic.consonance_field_level[idx] = level;
            landscape.acoustic.consonance_field_level_eff[idx] = level;
            landscape.acoustic.consonance_field_score[idx] = level;
            landscape.acoustic.subjective_intensity[idx] = mass / du[idx];
        }
        landscape
    }

    #[test]
    #[should_panic(expected = "scan length mismatch: subjective_intensity")]
    fn observation_rejects_density_scan_length_mismatch() {
        let mut landscape = test_landscape(0.0, &[]);
        landscape.acoustic.subjective_intensity.pop();
        ListenerTwin::default().observe_presentation_landscape(0.0, 0, 0, &landscape);
    }

    #[test]
    #[should_panic(expected = "scan length mismatch: consonance_field_level_eff")]
    fn silent_observation_rejects_level_scan_length_mismatch() {
        let mut landscape = test_landscape(0.0, &[]);
        landscape.acoustic.consonance_field_level_eff.pop();
        ListenerTwin::default().observe_presentation_landscape(0.0, 0, 0, &landscape);
    }

    #[test]
    #[should_panic(expected = "scan length mismatch: listener_erb_du_scan")]
    fn observation_rejects_cached_grid_width_length_mismatch() {
        let landscape = test_landscape(0.0, &[]);
        let mut twin = ListenerTwin::default();
        twin.observe_presentation_landscape(0.0, 0, 0, &landscape);
        twin.erb_du_scan.pop();
        twin.observe_presentation_landscape(0.01, 1, 1, &landscape);
    }

    #[test]
    fn equal_mass_at_different_frequencies_contributes_equally_to_stability() {
        let landscape = test_landscape(0.0, &[(2, 0.2, 1.0), (20, 0.8, 1.0)]);
        assert_ne!(
            landscape.acoustic.subjective_intensity[2],
            landscape.acoustic.subjective_intensity[20]
        );
        let state = ListenerTwin::default().observe_presentation_landscape(0.0, 0, 0, &landscape);

        assert!((state.stability_level - 0.5).abs() < 1e-6);
    }

    #[test]
    fn component_weighted_sensation_uses_stability_weights_without_valuation() {
        // Bin 3 ascends into bin 2's component (mass 1.5); bin 20 is its own (mass 1.0).
        let mut landscape = test_landscape(0.0, &[(2, 0.2, 1.0), (3, 0.9, 0.5), (20, 0.8, 1.0)]);
        landscape.acoustic.harmonicity01.fill(1.0);
        landscape.acoustic.roughness01.fill(1.0);
        for (idx, h01, r01) in [(2, 0.2, 0.6), (20, 0.8, 0.0)] {
            landscape.acoustic.harmonicity01[idx] = h01;
            landscape.acoustic.roughness01[idx] = r01;
        }
        let (h, r) = component_weighted_sensation(&landscape).unwrap();
        assert!((h - 0.44).abs() < 1e-6, "h={h}");
        assert!((r - 0.36).abs() < 1e-6, "r={r}");

        // The listener's stability uses the same component weights and peak bins.
        let state = ListenerTwin::default().observe_presentation_landscape(0.0, 0, 0, &landscape);
        assert!((state.stability_level - h).abs() < 1e-6);

        // Valuation views do not enter the sensation.
        landscape.acoustic.consonance_field_level_eff.fill(0.0);
        landscape.acoustic.consonance_field_score.fill(-3.0);
        assert_eq!(component_weighted_sensation(&landscape), Some((h, r)));

        assert_eq!(
            component_weighted_sensation(&test_landscape(0.5, &[])),
            None
        );
    }

    #[test]
    fn equal_mass_at_different_frequencies_contributes_equally_to_resolution() {
        let landscape = test_landscape(
            0.0,
            &[(2, 0.0, 1.0), (3, 0.2, 0.0), (20, 0.0, 1.0), (21, 0.8, 0.0)],
        );
        let mut twin = ListenerTwin::new(ListenerTwinConfig {
            prediction_enabled: true,
            reachable_cents: 100.0,
            movement_cost_per_oct: 0.0,
            gain_scale: 1.0,
        });
        let state = twin.observe_presentation_landscape(0.0, 0, 0, &landscape);

        assert!((state.nearby_improvement_level - 0.5).abs() < 1e-6);
    }

    #[test]
    fn audible_evidence_threshold_uses_mass_instead_of_density_sum() {
        let below = test_landscape(0.2, &[(2, 0.2, AUDIBLE_EVIDENCE_EPS * 0.5)]);
        assert!(below.acoustic.subjective_intensity[2] > AUDIBLE_EVIDENCE_EPS);
        let mut twin = ListenerTwin::default();
        let silent = twin.observe_presentation_landscape(0.0, 0, 0, &below);
        assert_eq!(silent.stability_level, NEUTRAL_STABILITY_LEVEL);

        let above = test_landscape_with_space(
            Log2Space::new(1000.0, 16_000.0, 1),
            0.2,
            &[(2, 0.2, AUDIBLE_EVIDENCE_EPS * 2.0)],
        );
        assert!(above.acoustic.subjective_intensity[2] < AUDIBLE_EVIDENCE_EPS);
        let audible = twin.observe_presentation_landscape(0.01, 1, 1, &above);
        assert!((audible.stability_level - 0.2).abs() < 1e-6);
    }

    #[test]
    fn grid_width_cache_updates_for_same_length_space_with_different_frequencies() {
        let low = test_landscape(0.0, &[(2, 0.2, 1.0), (20, 0.8, 1.0)]);
        let high = test_landscape_with_space(
            Log2Space::new(400.0, 1600.0, 12),
            0.0,
            &[(2, 0.2, 1.0), (20, 0.8, 1.0)],
        );
        assert_eq!(low.acoustic.space.n_bins(), high.acoustic.space.n_bins());
        let mut twin = ListenerTwin::default();
        twin.observe_presentation_landscape(0.0, 0, 0, &low);
        let old_widths = twin.erb_du_scan.clone();
        let state = twin.observe_presentation_landscape(0.01, 1, 1, &high);

        assert_ne!(twin.erb_du_scan, old_widths);
        assert!((state.stability_level - 0.5).abs() < 1e-6);
        let cached_ptr = twin.erb_du_scan.as_ptr();
        twin.observe_presentation_landscape(0.02, 2, 2, &high);
        assert_eq!(twin.erb_du_scan.as_ptr(), cached_ptr);
    }

    #[test]
    fn stable_presentation_has_low_tension() {
        let landscape = test_landscape(0.90, &[(12, 0.90, 1.0)]);
        let mut twin = ListenerTwin::default();

        let state = twin.observe_presentation_landscape(0.0, 10, 8, &landscape);

        assert!(state.stability_level > 0.89);
        assert!(state.nearby_improvement_level < 0.05);
        assert!(state.static_pull_level < 0.05);
        assert_eq!(state.analysis_lag_frames, 2);
    }

    #[test]
    fn silent_presentation_has_neutral_stability_and_no_tension() {
        let landscape = test_landscape(0.0, &[]);
        let mut twin = ListenerTwin::default();

        let state = twin.observe_presentation_landscape(0.0, 0, 0, &landscape);

        assert_eq!(state.stability_level, NEUTRAL_STABILITY_LEVEL);
        assert_eq!(state.nearby_improvement_level, 0.0);
        assert_eq!(state.static_pull_level, 0.0);
    }

    #[test]
    fn nearby_stable_target_increases_resolvability() {
        let landscape = test_landscape(0.20, &[(12, 0.20, 1.0), (14, 0.90, 0.0)]);
        let mut twin = ListenerTwin::new(ListenerTwinConfig {
            prediction_enabled: true,
            reachable_cents: 240.0,
            movement_cost_per_oct: 0.05,
            gain_scale: 0.20,
        });

        let state = twin.observe_presentation_landscape(0.0, 0, 0, &landscape);

        assert!(state.stability_level < 0.25);
        assert!(state.nearby_improvement_level > 0.9);
        assert!(state.static_pull_level > 0.7);
    }

    #[test]
    fn unstable_without_reachable_target_is_not_tension() {
        let landscape = test_landscape(0.20, &[(12, 0.20, 1.0), (20, 0.90, 0.0)]);
        let mut twin = ListenerTwin::new(ListenerTwinConfig {
            prediction_enabled: true,
            reachable_cents: 120.0,
            movement_cost_per_oct: 0.05,
            gain_scale: 0.20,
        });

        let state = twin.observe_presentation_landscape(0.0, 0, 0, &landscape);

        assert!(state.stability_level < 0.25);
        assert!(state.nearby_improvement_level < 0.05);
        assert!(state.static_pull_level < 0.05);
    }

    #[test]
    fn sparse_components_match_bin_consumer_exactly() {
        for (lo, hi, bins) in [(100.0, 400.0, 12), (55.0, 8000.0, 96), (1000.0, 16000.0, 6)] {
            let space = Log2Space::new(lo, hi, bins);
            let n = space.n_bins();
            for active in [
                vec![],
                vec![(2, 0.2, 1.0)],
                vec![(0, 0.35, 0.01), (n / 2, 0.75, 2.0), (n - 1, 0.1, 0.5)],
            ] {
                let mut landscape = test_landscape_with_space(space.clone(), 0.4, &active);
                for (i, level) in landscape
                    .acoustic
                    .consonance_field_level_eff
                    .iter_mut()
                    .enumerate()
                {
                    if !active.iter().any(|a| a.0 == i) {
                        *level = (i % 7) as f32 / 7.0;
                    }
                }
                let du = erb_grid(&space).1;
                for movement_cost in [0.0, 0.05, 0.45] {
                    let config = ListenerTwinConfig {
                        movement_cost_per_oct: movement_cost,
                        ..Default::default()
                    };
                    let mut twin = ListenerTwin::new(config);
                    twin.observe_presentation_landscape(0.0, 0, 0, &landscape);
                    twin.prepare_components(&landscape);
                    assert_eq!(
                        weighted_stability_level(&landscape, &twin.component_mass_scan),
                        bin_weighted_stability_level(&landscape, &du)
                    );
                    assert_eq!(
                        weighted_resolution_gain(
                            &landscape,
                            &twin.component_mass_scan,
                            &twin.component_peak_bin,
                            &config
                        ),
                        bin_weighted_resolution_gain(&landscape, &du, &config)
                    );
                    for &(i, _, _) in &active {
                        assert_eq!(twin.component_peak_bin[i], i);
                    }
                }
            }
        }
    }

    #[test]
    fn two_bin_component_has_no_internal_resolution_move() {
        let landscape = test_landscape(0.1, &[(12, 0.4, 0.75), (13, 0.9, 0.25)]);
        let du = erb_grid(&landscape.acoustic.space).1;
        let mut twin = ListenerTwin::default();
        let state = twin.observe_presentation_landscape(0.0, 1, 0, &landscape);
        assert_eq!(twin.component_peak_bin[12], 12);
        assert_eq!(twin.component_peak_bin[13], 12);
        assert_eq!(
            twin.component_mass_scan
                .iter()
                .filter(|&&w| w > 0.0)
                .count(),
            1
        );
        assert_eq!(state.stability_level, 0.4);
        assert_eq!(state.nearby_improvement_level, 0.0);
        assert_eq!(state.static_pull_level, 0.0);
        assert!(bin_weighted_resolution_gain(&landscape, &du, &twin.config) > 0.0);
    }

    #[test]
    fn mass_plateaus_and_ascent_ties_have_deterministic_owners() {
        let mut landscape = test_landscape(0.4, &[]);
        let mut twin = ListenerTwin::default();
        twin.observe_presentation_landscape(0.0, 0, 0, &landscape);
        twin.erb_du_scan.fill(1.0);
        for (i, mass) in [
            (2, 1.0),
            (3, 1.0),
            (4, 2.0),
            (7, 4.0),
            (8, 2.0),
            (9, 4.0),
            (12, 3.0),
            (13, 3.0),
        ] {
            landscape.acoustic.subjective_intensity[i] = mass;
        }
        twin.prepare_components(&landscape);
        for (i, peak) in [
            (2, 4),
            (3, 4),
            (4, 4),
            (7, 7),
            (8, 7),
            (9, 9),
            (12, 12),
            (13, 12),
        ] {
            assert_eq!(twin.component_peak_bin[i], peak, "bin {i}");
        }
        assert_eq!(twin.component_mass_scan[4], 4.0);
        assert_eq!(twin.component_mass_scan[7], 6.0);
        assert_eq!(twin.component_mass_scan[9], 4.0);
        assert_eq!(twin.component_mass_scan[12], 6.0);
        assert_eq!(twin.component_peak_bin[6], usize::MAX);
    }

    #[cfg(feature = "profile-alloc")]
    #[test]
    fn component_observation_reuses_hop_scratch() {
        let landscape = test_landscape(0.1, &[(12, 0.4, 0.75), (13, 0.9, 0.25)]);
        let mut twin = ListenerTwin::default();
        twin.observe_presentation_landscape(0.0, 0, 0, &landscape);
        crate::runtime_profile::begin_allocations();
        for frame in 1..65 {
            twin.observe_presentation_landscape(frame as f64 * 0.01, frame, frame - 1, &landscape);
        }
        let counts = crate::runtime_profile::finish_allocations().unwrap();
        assert_eq!((counts.count, counts.bytes), (0, 0));
        println!("AUD_M2_LISTENER_COMPONENT_ALLOC {counts:?}");
    }

    #[test]
    fn presentation_audio_transient_raises_attention() {
        let mut twin = ListenerTwin::with_sample_rate(48_000.0, ListenerTwinConfig::default());
        let quiet = vec![0.0f32; 256];
        let quiet_state = twin.observe_presentation_audio(0, 0, &quiet);

        let mut transient = vec![0.0f32; 256];
        transient[0] = 1.0;
        let active_state = twin.observe_presentation_audio(480, 1, &transient);

        assert!(quiet_state.attention_level < 0.01);
        assert!(active_state.attention_level > quiet_state.attention_level);
        assert!(active_state.has_state);
    }

    #[test]
    fn presentation_attention_decays_smoothly_after_transient() {
        let mut twin = ListenerTwin::with_sample_rate(48_000.0, ListenerTwinConfig::default());
        let quiet = vec![0.0f32; 256];
        twin.observe_presentation_audio(0, 0, &quiet);

        let mut transient = vec![0.0f32; 256];
        transient[0] = 1.0;
        let mut levels = vec![
            twin.observe_presentation_audio(256, 1, &transient)
                .attention_level,
        ];
        for frame in 2..60 {
            let state = twin.observe_presentation_audio(256 * frame, frame, &quiet);
            levels.push(state.attention_level);
        }

        // The attack is gathered for 40 ms, then attention fades without reaching zero.
        assert!(levels[8..].windows(2).all(|w| 0.0 < w[1] && w[1] < w[0]));
    }

    #[test]
    fn listener_rhythm_uses_internal_attention_vitality() {
        let mut twin = ListenerTwin::with_sample_rate(48_000.0, ListenerTwinConfig::default());
        let quiet = vec![0.0f32; 256];
        let state = twin.observe_presentation_audio(0, 0, &quiet);

        assert!(state.attention_level < 0.01);
        assert!(state.has_state);
    }
}
