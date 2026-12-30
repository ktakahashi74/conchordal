use super::placed::PlacedSource;
use super::telemetry::LifeRecord;
use super::voice::{PhonationBatch, SequenceField, SoundBody, Voice, VoiceMetadata};
use crate::core::landscape::{Landscape, LandscapeUpdate};
use crate::core::meter::MeterAdvance;
use crate::core::meter::MeterState;
use crate::core::timebase::{Tick, Timebase};
use crate::dcc_coupler::ListenerPressure;
use crate::life::arrival_cost::ArrivalSources;
use crate::life::generator_model::GeneratorModel;
use crate::scenario::control::{MAX_FREQ_HZ, MIN_FREQ_HZ};
use crate::scenario::{ControlUpdateMode, RespawnPolicy, SpawnStrategy, VoiceSpec};
use rand::{Rng, RngExt, SeedableRng, rngs::SmallRng};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use tracing::{debug, warn};

const DEFAULT_REPORT_FIRST_K: u32 = 10;

#[derive(Clone, Copy, Debug, Default)]
pub struct PredGateStats {
    pub raw_min: f32,
    pub raw_max: f32,
    pub raw_mean: f32,
    pub count: u32,
}

#[derive(Default)]
struct PredGateAccum {
    count: u32,
    raw_min: f32,
    raw_max: f32,
    raw_sum: f32,
}

impl PredGateAccum {
    fn push(&mut self, raw: f32) {
        if self.count == 0 {
            self.raw_min = raw;
            self.raw_max = raw;
        } else {
            self.raw_min = self.raw_min.min(raw);
            self.raw_max = self.raw_max.max(raw);
        }
        self.raw_sum += raw;
        self.count += 1;
    }

    fn finalize(&self) -> Option<PredGateStats> {
        if self.count == 0 {
            return None;
        }
        let inv = 1.0 / self.count as f32;
        Some(PredGateStats {
            raw_min: self.raw_min,
            raw_max: self.raw_max,
            raw_mean: self.raw_sum * inv,
            count: self.count,
        })
    }
}

/// A vacant seat whose replacement has not entered yet.
struct PendingEntry {
    population_id: u64,
    /// First frame at which the seat may be filled.
    from_frame: u64,
}

pub struct Community {
    pub(crate) harmonic_rhythm: bool,
    pub(crate) harmonic_ticks: Vec<u64>,
    /// Replacements waiting for a shared opportunity or for another try after a refusal.
    pending_entries: std::collections::VecDeque<PendingEntry>,
    /// Last shared opportunity used by an entry.
    shared_entry_tick: Option<u64>,
    /// Kept once a Population tunes its replacements by ear.
    pub(crate) recent_sound: std::sync::Arc<std::sync::Mutex<super::intonation::RecentSound>>,
    pub(crate) research: ResearchCommunity,
    pub(crate) rest_enabled: bool,
    pub(crate) onset_habituation_config: Option<(crate::core::habituation::HabituationParams, f64)>,
    pub(crate) body_metabolism: super::body_metabolism::BodyMetabolismPort,
    pub voices: Vec<Voice>,
    pub(crate) flora: Vec<super::flora::Flora>,
    pub(crate) rain: Vec<super::rain::Rain>,
    /// A placed source has ever been placed.
    pub(crate) has_placed_source: bool,
    /// A placed source reads a field without its own sound, so hops carry source PCM.
    pub(crate) has_placed_observer: bool,
    current_frame: u64,
    pub abort_requested: bool,
    pub global_coupling: f32,
    shutdown_gain: f32,
    pending_update: Option<LandscapeUpdate>,
    time: Timebase,
    seed: u64,
    spawn_counter: u64,
    populations: BTreeMap<u64, RuntimePopulationState>,
    /// Sorted finite-score IDs. Consulted only at placement.
    pub(crate) loo_plan: Vec<u64>,
    pub(crate) loo_population_count: usize,
    births: u64,
    deaths: u64,
    death_observed: HashSet<u64>,
    next_runtime_id: u64,
    control_update_mode: ControlUpdateMode,
    pub(crate) collect_gate_prediction: bool,
    last_pred_gate_stats: Option<PredGateStats>,
    last_gate_boundary_in_hop: Option<bool>,
    last_phonation_onsets_in_hop: Option<u32>,
    death_records: Vec<LifeRecord>,
    auto_observe: Option<ObservationConfig>,
    runtime_events: Vec<RuntimeEvent>,
    phonation_gate_open_events: Vec<PhonationGateOpenEvent>,
    advance_scratch: AdvanceScratch,
    // Per-hop scratch buffers, held here so the hop paths reuse the capacity instead
    // of allocating a fresh Vec on the audio thread.
    gate_open_scratch: Vec<PhonationGateOpenEvent>,
    dead_id_scratch: Vec<u64>,
    population_sway: BTreeMap<u64, PopulationSway>,
}

#[cfg(feature = "research")]
#[derive(Default)]
pub(crate) struct ResearchCommunity {
    pub(crate) expression: Option<crate::scenario::expression::Expression>,
    spawn_support: SpawnSupportScratch,
    sequence_field: Option<Box<Landscape>>,
}

#[cfg(feature = "research")]
impl ResearchCommunity {
    fn spawn_choice(&self, enabled: bool) -> super::relation_choice::RelationChoice<'_> {
        super::relation_choice::RelationChoice {
            temporal: if enabled {
                self.spawn_support.relations.as_ref()
            } else {
                None
            },
            current: None,
        }
    }

    fn sequence_site(&self, site_id: u32) -> SequenceField<'_> {
        SequenceField((|| {
            let field = self.sequence_field.as_deref()?;
            if field.ecology.sites.is_empty() {
                return Some(field);
            }
            field
                .ecology
                .sites
                .iter()
                .find(|(id, _)| *id == site_id)
                .map(|(_, site)| site.as_ref())
        })())
    }
}

#[cfg(not(feature = "research"))]
#[derive(Default)]
pub(crate) struct ResearchCommunity;

#[cfg(not(feature = "research"))]
impl ResearchCommunity {
    #[inline(always)]
    fn spawn_choice(&self, _: bool) -> super::relation_choice::RelationChoice<'_> {
        super::relation_choice::RelationChoice::default()
    }

    #[inline(always)]
    fn sequence_site(&self, _: u32) -> SequenceField<'_> {
        SequenceField::default()
    }
}

#[derive(Default)]
#[cfg(feature = "research")]
struct SpawnSupportScratch {
    scores_and_masses: [Vec<f64>; 2],
    relations: Option<crate::temporal_cognition::harmonic_relations::consumer::Use>,
    weights: Vec<f64>,
    candidates: Vec<usize>,
}

/// Shared 1/f participation process of one Population (`sway()`).
#[derive(Debug, Clone)]
struct PopulationSway {
    process: super::time::sway::Sway,
    rng: rand::rngs::SmallRng,
    g: f32,
}

#[derive(Debug, Clone)]
struct RuntimePopulationState {
    capture_loo: bool,
    origin: Option<crate::scenario::PlacementOrigin>,
    template: VoiceSpec,
    strategy: Option<SpawnStrategy>,
    respawn_policy: RespawnPolicy,
    respawn_settle_strategy: Option<SpawnStrategy>,
    respawn_capacity: usize,
    respawn_min_c_level: Option<f32>,
    respawn_background_death_rate_per_sec: f32,
    crowding_target_same: bool,
    crowding_target_other: bool,
    released: bool,
    next_member_idx: usize,
    spawn_count_hint: usize,
}

#[derive(Debug, Clone, Copy)]
struct SpawnParams {
    id: u64,
    population_id: u64,
    member_idx: usize,
    resolved_freq_hz: f32,
    parent_id: Option<u64>,
    parent_generation: Option<u32>,
    reason: SpawnReason,
    spacing_met: Option<bool>,
}

#[derive(Debug, Clone, Copy)]
struct ObservationConfig {
    first_k: u32,
}

#[derive(Clone, Copy)]
struct ParentCandidate {
    id: u64,
    freq_hz: f32,
    energy: f32,
    generation: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpawnReason {
    Initial,
    Respawn,
}

#[derive(Debug, Clone)]
pub struct RuntimeEvent {
    pub time_sec: f64,
    pub population_id: u64,
    pub voice_id: u64,
    pub member_idx: usize,
    pub freq_hz: f32,
    pub parent_id: Option<u64>,
    pub generation: u32,
    pub reason: SpawnReason,
    pub spacing_met: Option<bool>,
}

/// A `phonate_when_viable()` gate's false->true latch moment (see
/// `Voice::update_phonation_gate`). `Immediate`-gated voices never emit this.
#[derive(Debug, Clone)]
pub struct PhonationGateOpenEvent {
    pub time_sec: f64,
    pub population_id: u64,
    pub voice_id: u64,
    pub consonance: f32,
}

#[derive(Default)]
struct AdvanceScratch {
    freq_snapshot: Vec<(u64, u64, f32)>,
    population_visibility: HashMap<u64, (bool, bool)>,
    neighbor_pitch_log2: Vec<f32>,
    neighbor_salience: Vec<f32>,
    commit_queue: Vec<CommitQueueEntry>,
}

#[derive(Clone, Copy, Debug)]
struct CommitQueueEntry {
    voice_idx: usize,
}

mod actions;
mod frequency;
mod respawn;
mod social;

pub(crate) use frequency::{field_density_mass, field_target_mass};

impl Community {
    #[cfg(test)]
    pub(crate) fn rng_state_for_test(&self) -> String {
        format!(
            "{:?}",
            (
                self.seed,
                self.spawn_counter,
                self.current_frame,
                &self.population_sway
            )
        )
    }

    const CONTROL_STEP_SAMPLES: usize = 64;

    pub fn new(time: Timebase) -> Self {
        debug!("Community sample rate: {:.1} Hz", time.fs);
        Self {
            harmonic_rhythm: false,
            harmonic_ticks: Vec::new(),
            pending_entries: std::collections::VecDeque::new(),
            shared_entry_tick: None,
            recent_sound: std::sync::Arc::new(std::sync::Mutex::new(
                super::intonation::RecentSound::new(time.fs),
            )),
            research: Default::default(),

            body_metabolism: Default::default(),

            rest_enabled: false,
            onset_habituation_config: None,
            voices: Vec::new(),
            flora: Vec::new(),
            has_placed_source: false,
            rain: Vec::new(),
            has_placed_observer: false,
            current_frame: 0,
            abort_requested: false,
            global_coupling: 1.0,
            shutdown_gain: 1.0,
            pending_update: None,
            time,
            seed: 0,
            spawn_counter: 0,
            populations: BTreeMap::new(),
            loo_plan: Vec::new(),
            loo_population_count: 0,
            births: 0,
            deaths: 0,
            death_observed: HashSet::new(),
            next_runtime_id: 1,
            control_update_mode: ControlUpdateMode::SnapshotPhased,
            collect_gate_prediction: true,
            last_pred_gate_stats: None,
            last_gate_boundary_in_hop: None,
            last_phonation_onsets_in_hop: None,
            death_records: Vec::new(),
            auto_observe: None,
            runtime_events: Vec::new(),
            phonation_gate_open_events: Vec::new(),
            advance_scratch: AdvanceScratch::default(),

            gate_open_scratch: Vec::new(),
            dead_id_scratch: Vec::new(),
            population_sway: BTreeMap::new(),
        }
    }

    pub(crate) fn population_origin(&self, id: u64) -> Option<crate::scenario::PlacementOrigin> {
        self.populations
            .get(&id)
            .and_then(|population| population.origin)
    }

    pub(crate) fn captures_loo(&self, id: u64) -> bool {
        self.populations.get(&id).is_some_and(|p| p.capture_loo)
    }

    pub(crate) fn can_respawn(&self, id: u64) -> bool {
        self.populations.get(&id).is_some_and(|p| {
            !p.released && !matches!(p.respawn_policy, crate::scenario::RespawnPolicy::None)
        })
    }

    pub(crate) fn population_count(&self) -> usize {
        self.populations.len()
    }

    /// Placed non-Voice sources, Flora before Rain. The order fixes the habitat sum.
    pub(crate) fn placed(&self) -> impl Iterator<Item = &dyn PlacedSource> {
        self.flora
            .iter()
            .map(|f| f as &dyn PlacedSource)
            .chain(self.rain.iter().map(|r| r as &dyn PlacedSource))
    }

    pub(crate) fn placed_mut(&mut self) -> impl Iterator<Item = &mut dyn PlacedSource> {
        super::placed::chain_mut(&mut self.flora, &mut self.rain)
    }

    /// Metabolism source PCM and the placed sources, borrowed together for one render.
    pub(crate) fn render_inputs(
        &mut self,
    ) -> (
        &mut [crate::core::stream::loo::SourcePcm],
        impl Iterator<Item = &mut dyn PlacedSource>,
    ) {
        (
            self.body_metabolism.source_pcm(),
            super::placed::chain_mut(&mut self.flora, &mut self.rain),
        )
    }

    pub(crate) fn drop_finished_placed(&mut self) {
        self.flora.retain(|flora| !flora.is_finished());
        self.rain.retain(|rain| !rain.is_finished());
    }

    /// Births and deaths since the start; each reader keeps its own interval mark.
    pub(crate) fn lifecycle_totals(&self) -> (u64, u64) {
        (self.births, self.deaths)
    }

    pub(crate) fn active_population_ids(&self) -> Vec<u64> {
        self.populations
            .iter()
            .filter_map(|(population_id, state)| (!state.released).then_some(*population_id))
            .collect()
    }

    pub fn set_seed(&mut self, seed: u64) {
        self.seed = seed;
    }

    pub fn set_control_update_mode(&mut self, mode: ControlUpdateMode) {
        self.control_update_mode = mode;
    }

    pub fn enable_auto_observe(&mut self) {
        self.auto_observe = Some(ObservationConfig {
            first_k: DEFAULT_REPORT_FIRST_K,
        });
    }

    pub fn reserve_runtime_ids_through(&mut self, max_id: u64) {
        self.track_runtime_id(max_id);
    }

    pub fn drain_runtime_events(&mut self) -> Vec<RuntimeEvent> {
        std::mem::take(&mut self.runtime_events)
    }

    pub fn drain_phonation_gate_open_events(&mut self) -> Vec<PhonationGateOpenEvent> {
        std::mem::take(&mut self.phonation_gate_open_events)
    }

    pub fn take_death_records(&mut self) -> Vec<LifeRecord> {
        std::mem::take(&mut self.death_records)
    }

    fn current_time_sec(&self) -> f64 {
        let tick = self.time.frame_start_tick(self.current_frame);
        self.time.tick_to_sec(tick)
    }

    fn spawn_seed(&self, population_id: u64, count: usize, seq: u64) -> u64 {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.seed.hash(&mut hasher);
        self.current_frame.hash(&mut hasher);
        seq.hash(&mut hasher);
        count.hash(&mut hasher);
        population_id.hash(&mut hasher);
        hasher.finish() ^ 0x9E37_79B9_7F4A_7C15
    }

    fn track_runtime_id(&mut self, id: u64) {
        if id >= self.next_runtime_id {
            self.next_runtime_id = id.saturating_add(1).max(1);
        }
    }

    fn allocate_runtime_id(&mut self) -> u64 {
        loop {
            let id = self.next_runtime_id.max(1);
            self.next_runtime_id = self.next_runtime_id.wrapping_add(1).max(1);
            if self.voices.iter().all(|v| v.id() != id) {
                return id;
            }
        }
    }

    fn normal_sample<R: Rng + ?Sized>(rng: &mut R) -> f32 {
        let u1 = (1.0 - rng.random::<f32>()).max(1e-7);
        let u2 = rng.random::<f32>();
        let mag = (-2.0 * u1.ln()).sqrt();
        let theta = std::f32::consts::TAU * u2;
        mag * theta.cos()
    }

    fn background_turnover_seed(&self, substep_idx: usize) -> u64 {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.seed.hash(&mut hasher);
        self.current_frame.hash(&mut hasher);
        substep_idx.hash(&mut hasher);
        hasher.finish() ^ 0xBADC_0FFE_E0DD_F00D
    }

    pub fn add_voice(&mut self, mut voice: Voice) {
        let id = voice.id();
        if self.voices.iter().any(|a| a.id() == id) {
            warn!("AddVoice: id collision for {id}");
            return;
        }
        self.track_runtime_id(id);
        voice.configure_control_hop(self.time.hop, Self::CONTROL_STEP_SAMPLES, self.time.fs);
        if let (Some(gap), Some((params, period))) = (
            &mut voice.phonation_engine.span.habituation,
            self.onset_habituation_config,
        ) {
            gap.configure(params, period);
        }
        if let (Some(response), Some((params, _))) =
            (&mut voice.pitch_ctl.respond, self.onset_habituation_config)
        {
            response.configure(params);
        }
        self.rest_enabled |= voice.phonation_engine.tracks_tails();
        #[cfg(feature = "research")]
        {
            if let Some(sequence) = &mut voice.pitch_ctl.research.own_sequence
                && self
                    .voices
                    .iter()
                    .filter(|v| {
                        v.pitch_ctl
                            .research
                            .own_sequence
                            .as_ref()
                            .is_some_and(|s| s.resident)
                    })
                    .count()
                    >= 16
            {
                warn!(
                    voice_id = id,
                    "follow_own_sequence: resident state resource limit; disabled until replacement"
                );
                sequence.reject_residency();
            }
            if let Some(me) = &mut voice.pitch_ctl.research.melodic
                && self
                    .voices
                    .iter()
                    .filter(|v| {
                        v.pitch_ctl
                            .research
                            .melodic
                            .as_ref()
                            .is_some_and(|s| s.resident)
                    })
                    .count()
                    >= 16
            {
                warn!(
                    voice_id = id,
                    "melodic_continuity: resident state resource limit; disabled until replacement"
                );
                me.reject_residency();
            }
        }
        self.voices.push(voice);
    }

    pub fn set_current_frame(&mut self, frame: u64) {
        self.current_frame = frame;
    }

    pub fn last_pred_gate_stats(&self) -> Option<PredGateStats> {
        self.last_pred_gate_stats
    }

    pub fn last_gate_boundary_in_hop(&self) -> Option<bool> {
        self.last_gate_boundary_in_hop
    }

    pub fn last_phonation_onsets_in_hop(&self) -> Option<u32> {
        self.last_phonation_onsets_in_hop
    }

    /// One batch per Voice, including policy facts when no sound command is emitted.
    pub fn collect_phonation_batches(
        &mut self,
        generator_model: &mut GeneratorModel,
        landscape: &Landscape,
        now: Tick,
    ) -> Vec<PhonationBatch> {
        let mut batches = Vec::new();
        let count = self.collect_phonation_batches_into(
            generator_model,
            landscape,
            now,
            &Default::default(),
            &mut batches,
        );
        batches.truncate(count);
        batches
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn collect_phonation_batches_into(
        &mut self,
        generator_model: &mut GeneratorModel,
        landscape: &Landscape,
        now: Tick,
        arrival: &ArrivalSources<'_>,
        out: &mut Vec<PhonationBatch>,
    ) -> usize {
        let tb = generator_model.time;
        let hop_tick = (tb.hop as Tick).max(1);
        let frame_end = now.saturating_add(hop_tick);
        let gate_boundary_in_hop = generator_model
            .next_gate_tick_est
            .is_some_and(|gate_tick| gate_tick > now && gate_tick <= frame_end);
        let pred_scan = if self.collect_gate_prediction {
            generator_model.predict_consonance_field_level_next_gate()
        } else {
            None
        }
        .filter(|_| gate_boundary_in_hop)
        .map(|(_, scan)| scan);
        let mut pred_acc = PredGateAccum::default();
        let mut phonation_onsets_in_hop = 0u32;
        let mut used = 0usize;
        if self.harmonic_rhythm {
            self.update_loo_ownership(landscape);
            self.prepare_substep_snapshot(self.crowding_active());
            for i in 0..self.voices.len() {
                if self.voices[i].harmonic.member {
                    self.fill_neighbors_from_snapshot(
                        self.voices[i].id(),
                        self.voices[i].metadata.population_id,
                    );
                    self.voices[i]
                        .harmonic
                        .neighbors
                        .0
                        .clone_from(&self.advance_scratch.neighbor_pitch_log2);
                    self.voices[i]
                        .harmonic
                        .neighbors
                        .1
                        .clone_from(&self.advance_scratch.neighbor_salience);
                }
            }
        }
        let auto_observe_enabled = self.auto_observe.is_some();
        let time_sec = self.current_time_sec();
        for (&population_id, population) in &self.populations {
            if population.template.control.phonation.sway > 0.0
                && !self.population_sway.contains_key(&population_id)
            {
                let mut rng = <rand::rngs::SmallRng as rand::SeedableRng>::seed_from_u64(
                    self.seed ^ population_id.wrapping_mul(0x5357_4159_5f50_4f50),
                );
                let process = super::time::sway::Sway::new(&mut rng);
                self.population_sway.insert(
                    population_id,
                    PopulationSway {
                        process,
                        rng,
                        g: 0.0,
                    },
                );
            }
        }
        let hop_sec = hop_tick as f32 / tb.fs;
        for sway in self.population_sway.values_mut() {
            sway.g = sway.process.advance(hop_sec, &mut sway.rng);
        }
        let population_sway = &self.population_sway;
        let gate_open_events = &mut self.gate_open_scratch;
        gate_open_events.clear();
        for voice in &mut self.voices {
            let landscape = landscape.at_site(voice.effective_control.body.site_id);
            if used == out.len() {
                out.push(PhonationBatch::default());
            }
            let batch = &mut out[used];
            voice.prepare_phonation_batch(batch);
            let consonance = landscape.evaluate_pitch_level(voice.body.base_freq_hz());
            let was_gate_open = voice.phonation_gate_open();
            if let Some(scan) = pred_scan.as_ref() {
                let gain_raw = generator_model
                    .sample_scan_field_level(scan, voice.body.base_freq_hz())
                    .clamp(0.0, 1.0);
                pred_acc.push(gain_raw);
            }
            let arrival_context = arrival.for_voice(voice, now);
            let depth = voice.effective_control.phonation.sway;
            voice.phonation_engine.participation_activity = if depth > 0.0 {
                population_sway
                    .get(&voice.metadata.population_id)
                    .map_or(1.0, |sway| (depth * sway.g).exp2().min(1.0))
            } else {
                1.0
            };
            voice.pitch_ctl.dwell_trace_enabled = auto_observe_enabled;
            #[cfg(feature = "research")]
            {
                if let Some(me) = &mut voice.pitch_ctl.research.melodic {
                    me.trace_enabled = auto_observe_enabled;
                }
                if let Some(sequence) = &mut voice.pitch_ctl.research.own_sequence {
                    sequence.trace_enabled = auto_observe_enabled;
                }
            }
            if let Some(gap) = &mut voice.phonation_engine.span.habituation {
                gap.observe(landscape, now);
                gap.trace_enabled = auto_observe_enabled;
            }
            #[cfg(feature = "research")]
            {
                voice.phonation_engine.research.expression_active = self
                    .research
                    .expression
                    .is_some_and(|e| now as f64 >= e.start * f64::from(tb.fs));
                if let super::phonation_engine::PhonationClock::Coupling(clock) =
                    &mut voice.phonation_engine.clock
                {
                    clock.research.expression = self.research.expression.filter(|e| e.ritard > 0.0);
                }
                voice.refresh_support_actions(landscape, &tb, now);
            }
            if voice.harmonic.member {
                voice.tick_harmonic(&tb, now, landscape, &self.harmonic_ticks, batch);
            } else {
                voice.tick_phonation_into_with_arrival(
                    &tb,
                    now,
                    &landscape.rhythm,
                    consonance,
                    arrival_context.as_ref(),
                    Some(&landscape.acoustic.space),
                    self.research
                        .sequence_site(voice.effective_control.body.site_id),
                    batch,
                );
            }
            voice.phonation_engine.felt.executed(batch);
            #[cfg(feature = "research")]
            {
                voice.finish_sequence_execution(batch, frame_end);
                if let Some(phrase) = &mut voice.phonation_engine.research.phrase_boundary {
                    for tone in &mut batch.tones {
                        tone.phrase = Some(phrase.tone(tone.tone_id));
                    }
                    // A discarded materialization must never transfer its reservation.
                    phrase.selected = None;
                }
            }
            if auto_observe_enabled && !was_gate_open && voice.phonation_gate_open() {
                gate_open_events.push(PhonationGateOpenEvent {
                    time_sec,
                    population_id: voice.metadata.population_id,
                    voice_id: voice.id(),
                    consonance,
                });
            }
            phonation_onsets_in_hop = phonation_onsets_in_hop
                .saturating_add(batch.onsets.len().min(u32::MAX as usize) as u32);
            // Silent owners still carry current policy facts and must not appear retired.
            used += 1;
        }
        self.last_gate_boundary_in_hop = Some(gate_boundary_in_hop);
        self.last_phonation_onsets_in_hop = Some(phonation_onsets_in_hop);
        self.last_pred_gate_stats = pred_acc.finalize();
        self.phonation_gate_open_events
            .append(&mut self.gate_open_scratch);
        used
    }

    fn spawn_one(&mut self, params: SpawnParams, spec: &VoiceSpec, landscape: &Landscape) {
        let SpawnParams {
            id,
            population_id,
            member_idx,
            resolved_freq_hz,
            parent_id,
            parent_generation,
            reason,
            spacing_met,
        } = params;
        if self.voices.iter().any(|v| v.id() == id) {
            warn!("Spawn: id collision for {id} in population {population_id}");
            return;
        }

        let generation = parent_generation.map_or(0, |g| g + 1);
        let mut control = spec.control.clone();
        control.pitch.freq = resolved_freq_hz.clamp(MIN_FREQ_HZ, MAX_FREQ_HZ);
        let metadata = VoiceMetadata {
            population_id,
            member_idx,
            generation,
            parent_id,
        };
        let cfg = VoiceSpec {
            control: control.clone(),
            lifecycle: spec.lifecycle.clone(),
        };
        let landscape = landscape.at_site(spec.control.body.site_id);
        let mut spawned = cfg.spawn_with_landscape(
            id,
            self.current_frame,
            metadata,
            self.time.fs,
            Some(landscape),
            self.seed,
        );
        spawned.pitch_ctl.ear = Some(super::intonation::Ear::new(
            &self.recent_sound,
            &spawned.body_snapshot(),
        ));
        spawned.birth_tick = Some(self.time.frame_start_tick(self.current_frame));
        if let Some(observe) = self.auto_observe {
            spawned.life_accumulator = Some(super::telemetry::LifeAccumulator::new(
                self.current_frame,
                observe.first_k,
                spawned.life.endurance_sec,
            ));
        }
        spawned.harmonic.member = self.harmonic_rhythm && control.supports_harmonic_rhythm();
        spawned.configure_control_hop(self.time.hop, Self::CONTROL_STEP_SAMPLES, self.time.fs);
        if let (Some(gap), Some((params, period))) = (
            &mut spawned.phonation_engine.span.habituation,
            self.onset_habituation_config,
        ) {
            gap.configure(params, period);
        }
        if let (Some(response), Some((params, _))) = (
            &mut spawned.pitch_ctl.respond,
            self.onset_habituation_config,
        ) {
            response.configure(params);
        }
        self.rest_enabled |= spawned.phonation_engine.tracks_tails();
        #[cfg(feature = "research")]
        {
            if let Some(sequence) = &mut spawned.pitch_ctl.research.own_sequence
                && self
                    .voices
                    .iter()
                    .filter(|v| {
                        v.pitch_ctl
                            .research
                            .own_sequence
                            .as_ref()
                            .is_some_and(|s| s.resident)
                    })
                    .count()
                    >= 16
            {
                warn!(
                    voice_id = id,
                    "follow_own_sequence: resident state resource limit; disabled until replacement"
                );
                sequence.reject_residency();
            }
            if let Some(me) = &mut spawned.pitch_ctl.research.melodic
                && self
                    .voices
                    .iter()
                    .filter(|v| {
                        v.pitch_ctl
                            .research
                            .melodic
                            .as_ref()
                            .is_some_and(|s| s.resident)
                    })
                    .count()
                    >= 16
            {
                warn!(
                    voice_id = id,
                    "melodic_continuity: resident state resource limit; disabled until replacement"
                );
                me.reject_residency();
            }
        }
        self.voices.push(spawned);
        self.births = self.births.saturating_add(1);
        self.track_runtime_id(id);
        if self.auto_observe.is_some() {
            self.runtime_events.push(RuntimeEvent {
                time_sec: self.current_time_sec(),
                population_id,
                voice_id: id,
                member_idx,
                freq_hz: resolved_freq_hz,
                parent_id,
                generation,
                reason,
                spacing_met,
            });
        }
    }

    /// Takes in the habitat sound radiated this hop, for the Voices that tune to it.
    pub(crate) fn hear(&self, habitat: &[f32]) {
        self.recent_sound
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .hear(habitat);
    }

    #[inline]
    fn pairwise_split_sign(a: u64, b: u64) -> f32 {
        if a == b {
            return 0.0;
        }
        let (lo, hi, orient) = if a < b { (a, b, 1.0) } else { (b, a, -1.0) };
        // Deterministic pair hash; orientation restores anti-symmetry:
        // sign(a,b) == -sign(b,a).
        let mut x = lo
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(hi.rotate_left(32))
            ^ 0xA076_1D64_78BD_642F;
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        let pair_sign = if (x & 1) == 0 { 1.0 } else { -1.0 };
        orient * pair_sign
    }

    pub fn take_pending_update(&mut self) -> Option<LandscapeUpdate> {
        self.pending_update.take()
    }

    /// Advance voice state without emitting audio (ScheduleRenderer is output authority).
    /// `samples_len` controls sub-stepping of control-rate updates within the block.
    pub fn advance(
        &mut self,
        samples_len: usize,
        current_frame: u64,
        dt_sec: f32,
        landscape: &Landscape,
    ) {
        self.advance_with_listener_pressure(
            samples_len,
            current_frame,
            dt_sec,
            landscape,
            ListenerPressure::default(),
        );
    }

    fn update_loo_ownership(&mut self, landscape: &Landscape) {
        for voice in &mut self.voices {
            let landscape = landscape.at_site(voice.effective_control.body.site_id);
            let owner = crate::life::owner::voice(voice.id(), voice.metadata.generation);
            let observation = landscape
                .ecology
                .observation(owner)
                .and_then(|s| s.perception.as_ref());
            #[cfg(feature = "research")]
            let temporal = landscape.harmonic.research.relations_weight != 0.
                || landscape.harmonic.research.continuation_weight != 0.;
            #[cfg(feature = "research")]
            let enabled = landscape.harmonic.research.support_weights.active() || temporal;
            let excluded = voice.effective_control.pitch.leave_self_out;
            #[cfg(feature = "research")]
            let density = landscape.support_single_density(voice.body.amp());
            #[cfg(feature = "research")]
            if enabled && (excluded || temporal) {
                voice.refresh_support_template(landscape);
            }
            if !excluded && let Some(response) = &mut voice.pitch_ctl.respond {
                response.core.pending = 0.;
                response.core.primed = false;
                response.core.listening_bins = 0;
            }
            let input = voice.pitch_ctl.loo_input_mut();
            #[cfg(feature = "research")]
            if temporal {
                input.research.relation_source =
                    crate::temporal_cognition::harmonic_relations::Source {
                        kind: crate::life::owner::VOICE,
                        id: voice.id,
                        generation: u64::from(voice.metadata.generation),
                    };
            }
            input.exact_score = observation.map(|s| s.score_scan.clone());
            input.onset_habituation_state_scan = observation
                .filter(|_| excluded)
                .and_then(|s| s.onset_habituation_state_scan.clone());
            input.onset_habituation_end = observation.map_or(0, |s| s.onset_habituation_end);
            input.onset_habituation_known = observation.is_some_and(|s| s.onset_habituation_known);
            #[cfg(feature = "research")]
            {
                input.research.support = if enabled && excluded {
                    observation.and_then(|s| s.support.clone())
                } else if temporal {
                    landscape.harmonic.support.clone()
                } else {
                    None
                };
            }
            if excluded
                && landscape.ecology.site_end.is_some()
                && Some(self.time.frame_start_tick(self.current_frame)) == voice.birth_tick
                && observation.is_none()
            {
                input.exact_score =
                    Some(landscape.acoustic.consonance_field_score.as_slice().into());
                #[cfg(feature = "research")]
                {
                    input.research.support = landscape.harmonic.support.clone();
                }
                if voice.effective_control.pitch.respond_to_onsets > 0. {
                    input.onset_habituation_state_scan =
                        Some(landscape.acoustic.onset_habituation_state_scan.clone());
                    input.onset_habituation_end = landscape.acoustic.onset_habituation_end;
                    input.onset_habituation_known = landscape.acoustic.onset_habituation_known;
                }
            }
            #[cfg(feature = "research")]
            {
                input.research.support_single_density = density;
                input.research.support_template = if enabled && (excluded || temporal) {
                    voice.research.support.template.clone()
                } else {
                    None
                };
                if temporal || input.research.relations.is_some() {
                    use crate::core::harmonic_support::preview::Observer;
                    use crate::temporal_cognition::harmonic_relations::consumer::Use;
                    let source = input.research.relation_source;
                    Use::refresh(
                        &mut input.research.relations,
                        landscape,
                        Some(source),
                        if excluded {
                            Observer::Excluded(owner)
                        } else {
                            Observer::Mixed
                        },
                        input.research.support.clone(),
                        input.research.support_template.clone(),
                        density,
                        self.time.fs,
                        self.time.frame_start_tick(self.current_frame),
                    );
                }
                if !excluded
                    && !input.research.support_warned
                    && landscape
                        .harmonic
                        .research
                        .support_weights
                        .0
                        .iter()
                        .any(|&w| w > 0.)
                {
                    tracing::warn!(
                        voice_id = voice.id,
                        "harmonic support movement requires leave_self_out(true); ignoring preferences for this Voice"
                    );
                    input.research.support_warned = true;
                }
            }
        }
    }

    pub(crate) fn advance_with_listener_pressure(
        &mut self,
        samples_len: usize,
        current_frame: u64,
        dt_sec: f32,
        landscape: &Landscape,
        listener_pressure: ListenerPressure,
    ) {
        self.current_frame = current_frame;
        if !dt_sec.is_finite() || dt_sec <= 0.0 {
            return;
        }
        // Sub-step updates to keep control-rate integration stable across hop sizes.
        let steps = (samples_len / Self::CONTROL_STEP_SAMPLES).max(1);
        let dt_step_sec = dt_sec / steps as f32;
        if !dt_step_sec.is_finite() || dt_step_sec <= 0.0 {
            return;
        }
        // Ownership has consumers beyond self-exclusion (temporal relations, the
        // support warning), so every Voice reads it each hop.
        self.update_loo_ownership(landscape);
        #[cfg(feature = "research")]
        if self
            .voices
            .iter()
            .any(|voice| voice.research.sequence_control.is_some())
        {
            let retained = self
                .research
                .sequence_field
                .get_or_insert_with(|| Box::new(Landscape::new(landscape.acoustic.space.clone())));
            retained.copy_sequence_pitch_inputs(landscape);
        }
        let mut rhythms = landscape.rhythm;
        for substep_idx in 0..steps {
            self.apply_background_turnover(dt_step_sec, substep_idx);
            // Control prepares the next unrendered hop; each adoption keeps its sample.
            let tick = self
                .time
                .frame_start_tick(current_frame.saturating_add(1))
                .saturating_add((substep_idx * samples_len / steps) as Tick);
            for voice in &mut self.voices {
                voice.set_control_tick(tick);
            }
            let crowding_active = self.crowding_active();
            match self.control_update_mode {
                ControlUpdateMode::SnapshotPhased => {
                    self.prepare_substep_snapshot(crowding_active);
                    self.decide_substep(
                        dt_step_sec,
                        &rhythms,
                        landscape,
                        crowding_active,
                        listener_pressure,
                    );
                    self.commit_substep(dt_step_sec, &rhythms, landscape);
                }
                ControlUpdateMode::SequentialRotating => {
                    self.advance_substep_sequential_current(
                        dt_step_sec,
                        &rhythms,
                        landscape,
                        crowding_active,
                        current_frame as usize + substep_idx,
                        listener_pressure,
                    );
                }
            }
            rhythms.advance_in_place(dt_step_sec);
        }

        self.apply_shutdown_fade(dt_sec);
    }

    fn crowding_active(&self) -> bool {
        self.voices
            .iter()
            .any(|v| v.is_alive() && v.effective_control.pitch.crowding_strength > 0.0)
    }

    // Spacing rules read configured pitches, including silent Voices on the habitat bus.
    fn habitat_base_hz(voice: &Voice) -> Option<f32> {
        voice
            .effective_control
            .body
            .routing
            .to_habitat
            .then(|| voice.body.base_freq_hz())
    }

    fn prepare_substep_snapshot(&mut self, crowding_active: bool) {
        let scratch = &mut self.advance_scratch;
        scratch.freq_snapshot.clear();
        scratch.population_visibility.clear();
        scratch.commit_queue.clear();
        if !crowding_active {
            return;
        }
        // Snapshot once per substep to avoid order-dependent updates.
        scratch.freq_snapshot.reserve(self.voices.len());
        for voice in &self.voices {
            if voice.is_alive()
                && let Some(hz) = Self::habitat_base_hz(voice)
            {
                scratch.freq_snapshot.push((
                    voice.id(),
                    voice.metadata.population_id,
                    hz.max(1.0).log2(),
                ));
            }
        }
        scratch
            .population_visibility
            .extend(self.populations.iter().map(|(&population_id, population)| {
                (
                    population_id,
                    (
                        population.crowding_target_same,
                        population.crowding_target_other,
                    ),
                )
            }));
    }

    fn decide_substep(
        &mut self,
        dt_step_sec: f32,
        rhythms: &MeterState,
        landscape: &Landscape,
        crowding_active: bool,
        listener_pressure: ListenerPressure,
    ) {
        // Decide phase: evaluate all alive voices against a stable snapshot.
        for voice_idx in 0..self.voices.len() {
            let (vid, actor_population_id, alive) = {
                let v = &self.voices[voice_idx];
                (v.id(), v.metadata.population_id, v.is_alive())
            };
            if !alive {
                continue;
            }
            if crowding_active {
                self.fill_neighbors_from_snapshot(vid, actor_population_id);
            }
            let neighbors = if crowding_active {
                self.advance_scratch.neighbor_pitch_log2.as_slice()
            } else {
                &[]
            };
            let neighbor_weights = if crowding_active {
                self.advance_scratch.neighbor_salience.as_slice()
            } else {
                &[]
            };
            if let Some(voice) = self.voices.get_mut(voice_idx) {
                let landscape = landscape.at_site(voice.effective_control.body.site_id);
                voice.decide_pitch_target_with_listener_pressure(
                    dt_step_sec,
                    rhythms,
                    landscape,
                    neighbors,
                    neighbor_weights,
                    listener_pressure,
                );
            }
            self.advance_scratch
                .commit_queue
                .push(CommitQueueEntry { voice_idx });
        }
    }

    fn fill_neighbors_from_snapshot(&mut self, actor_id: u64, actor_population_id: u64) {
        let scratch = &mut self.advance_scratch;
        scratch.neighbor_pitch_log2.clear();
        scratch.neighbor_salience.clear();
        scratch
            .neighbor_pitch_log2
            .reserve(scratch.freq_snapshot.len());
        scratch
            .neighbor_salience
            .reserve(scratch.freq_snapshot.len());
        for &(neighbor_id, neighbor_population_id, log2) in &scratch.freq_snapshot {
            if neighbor_id == actor_id {
                continue;
            }
            let visible = scratch
                .population_visibility
                .get(&neighbor_population_id)
                .map(|&(same_visible, other_visible)| {
                    Self::is_neighbor_visible(
                        actor_population_id,
                        neighbor_population_id,
                        same_visible,
                        other_visible,
                    )
                })
                .unwrap_or(neighbor_population_id == actor_population_id);
            if visible {
                scratch.neighbor_pitch_log2.push(log2);
                scratch
                    .neighbor_salience
                    .push(Self::pairwise_split_sign(actor_id, neighbor_id));
            }
        }
    }

    fn fill_neighbors_from_current_state(&mut self, actor_id: u64, actor_population_id: u64) {
        let scratch = &mut self.advance_scratch;
        scratch.neighbor_pitch_log2.clear();
        scratch.neighbor_salience.clear();
        scratch
            .neighbor_pitch_log2
            .reserve(self.voices.len().saturating_sub(1));
        scratch
            .neighbor_salience
            .reserve(self.voices.len().saturating_sub(1));
        for voice in &self.voices {
            if !voice.is_alive() || voice.id() == actor_id {
                continue;
            }
            let Some(hz) = Self::habitat_base_hz(voice) else {
                continue;
            };
            let neighbor_population_id = voice.metadata.population_id;
            let visible = self
                .populations
                .get(&neighbor_population_id)
                .map(|population| {
                    Self::is_neighbor_visible(
                        actor_population_id,
                        neighbor_population_id,
                        population.crowding_target_same,
                        population.crowding_target_other,
                    )
                })
                .unwrap_or(neighbor_population_id == actor_population_id);
            if visible {
                scratch.neighbor_pitch_log2.push(hz.max(1.0).log2());
                scratch
                    .neighbor_salience
                    .push(Self::pairwise_split_sign(actor_id, voice.id()));
            }
        }
    }

    #[inline]
    fn is_neighbor_visible(
        actor_population_id: u64,
        neighbor_population_id: u64,
        same_visible: bool,
        other_visible: bool,
    ) -> bool {
        if neighbor_population_id == actor_population_id {
            same_visible
        } else {
            other_visible
        }
    }

    fn commit_substep(&mut self, dt_step_sec: f32, rhythms: &MeterState, landscape: &Landscape) {
        // Commit phase: apply articulation/body/lifecycle after all decisions are fixed.
        // Contract: no insertion/removal/reordering of `self.voices` is allowed between
        // decide and commit; commit entries carry stable indices for this substep only.
        for entry in &self.advance_scratch.commit_queue {
            if let Some(voice) = self.voices.get_mut(entry.voice_idx)
                && voice.is_alive()
            {
                let landscape = landscape.at_site(voice.effective_control.body.site_id);
                if !self
                    .body_metabolism
                    .try_commit(voice, dt_step_sec, rhythms, landscape)
                {
                    voice.commit_decided_control(dt_step_sec, rhythms, landscape);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn advance_substep_sequential_current(
        &mut self,
        dt_step_sec: f32,
        rhythms: &MeterState,
        landscape: &Landscape,
        crowding_active: bool,
        order_offset: usize,
        listener_pressure: ListenerPressure,
    ) {
        if self.voices.is_empty() {
            return;
        }
        let count = self.voices.len();
        let start = order_offset % count;
        for offset in 0..count {
            let voice_idx = (start + offset) % count;
            let (vid, actor_population_id, alive) = {
                let v = &self.voices[voice_idx];
                (v.id(), v.metadata.population_id, v.is_alive())
            };
            if !alive {
                continue;
            }
            if crowding_active {
                self.fill_neighbors_from_current_state(vid, actor_population_id);
            } else {
                self.advance_scratch.neighbor_pitch_log2.clear();
                self.advance_scratch.neighbor_salience.clear();
            }
            let neighbors = if crowding_active {
                self.advance_scratch.neighbor_pitch_log2.as_slice()
            } else {
                &[]
            };
            let neighbor_weights = if crowding_active {
                self.advance_scratch.neighbor_salience.as_slice()
            } else {
                &[]
            };
            if let Some(voice) = self.voices.get_mut(voice_idx) {
                let landscape = landscape.at_site(voice.effective_control.body.site_id);
                voice.decide_pitch_target_with_listener_pressure(
                    dt_step_sec,
                    rhythms,
                    landscape,
                    neighbors,
                    neighbor_weights,
                    listener_pressure,
                );
                if !self
                    .body_metabolism
                    .try_commit(voice, dt_step_sec, rhythms, landscape)
                {
                    voice.commit_decided_control(dt_step_sec, rhythms, landscape);
                }
            }
        }
    }

    fn apply_shutdown_fade(&mut self, dt_sec: f32) {
        if !self.abort_requested {
            return;
        }
        let step = dt_sec / 0.05; // fade over ~50ms
        if step.is_finite() && step > 0.0 {
            self.shutdown_gain = (self.shutdown_gain - step).max(0.0);
        }
        if self.shutdown_gain <= 0.0 {
            self.voices.clear();
        }
    }

    fn apply_background_turnover(&mut self, dt_step_sec: f32, substep_idx: usize) {
        for voice in &mut self.voices {
            if voice.life.fade_depleted() && !voice.release.remove_pending {
                voice.start_remove_fade(0.0);
            }
        }
        if !dt_step_sec.is_finite() || dt_step_sec <= 0.0 {
            return;
        }
        let mut rng = SmallRng::seed_from_u64(self.background_turnover_seed(substep_idx));
        let mut dying_ids = Vec::new();
        for voice in &self.voices {
            if !voice.is_alive() || voice.release.remove_pending {
                continue;
            }
            let Some(population) = self.populations.get(&voice.metadata.population_id) else {
                continue;
            };
            if population.released {
                continue;
            }
            let rate = population.respawn_background_death_rate_per_sec;
            if !rate.is_finite() || rate <= 0.0 {
                continue;
            }
            let hazard = (rate * dt_step_sec).clamp(0.0, 1.0);
            if hazard > 0.0 && rng.random::<f32>() < hazard {
                dying_ids.push(voice.id());
            }
        }
        for id in dying_ids {
            if let Some(voice) = self.voices.iter_mut().find(|voice| voice.id() == id) {
                voice.start_remove_fade(0.0);
            }
        }
    }

    pub fn cleanup_dead(
        &mut self,
        current_frame: u64,
        _dt_sec: f32,
        scenario_finished: bool,
        landscape: &Landscape,
    ) {
        self.current_frame = current_frame;
        self.respawn_on_new_deaths(scenario_finished, landscape);

        let before_count = self.voices.len();
        let removed_ids = &mut self.dead_id_scratch;
        removed_ids.clear();
        let death_records = &mut self.death_records;
        self.voices.retain(|voice| {
            let keep = voice.should_retain();
            if !keep {
                removed_ids.push(voice.id());
                if let Some(ref acc) = voice.life_accumulator {
                    death_records.push(acc.finalize(
                        voice.id(),
                        voice.metadata.population_id,
                        current_frame,
                        None,
                        voice.metadata.generation,
                    ));
                }
            }
            keep
        });
        let removed_count = before_count - self.voices.len();
        self.deaths = self.deaths.saturating_add(removed_count as u64);
        self.loo_population_count = 0;
        // Natural death does not release a Population: its handle and settings stay valid
        // until the score or its scope releases it (ledger, "Every placement in an unbounded
        // loop must be released").
        self.populations.retain(|id, population| {
            let keep = !population.released
                || self
                    .voices
                    .iter()
                    .any(|voice| voice.metadata.population_id == *id && voice.is_alive());
            self.loo_population_count += usize::from(keep && population.capture_loo);
            keep
        });
        self.advance_scratch
            .population_visibility
            .retain(|id, _| self.populations.contains_key(id));
        for id in self.dead_id_scratch.drain(..) {
            self.death_observed.remove(&id);
        }

        if removed_count > 0 {
            let t = self
                .time
                .tick_to_sec(self.time.frame_start_tick(current_frame));
            debug!(
                "[t={t:.6}] Cleaned up {removed_count} dead voices. Remaining: {} (frame_idx={current_frame})",
                self.voices.len(),
            );
        }
    }
}

#[cfg(feature = "research")]
impl Community {
    pub(crate) fn prepare_support(&mut self, bins: usize) {
        self.research.spawn_support.scores_and_masses = std::array::from_fn(|_| vec![0.; bins]);
        self.research.spawn_support.weights.resize(bins, 0.);
        self.research.spawn_support.candidates.reserve(bins);
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "research")]
    mod research {
        use super::*;

        #[test]
        fn harmonic_relations_reach_default_voices_without_self_exclusion() {
            use crate::core::harmonic_support::{Geometry, Snapshot};
            use crate::core::harmonicity_kernel::{HarmonicityKernel, HarmonicityParams};
            let mut landscape = runtime_landscape();
            let space = landscape.acoustic.space.clone();
            let mut snapshot = Snapshot::new(Geometry::new(
                &space,
                &HarmonicityKernel::new(&space, HarmonicityParams::default()),
            ));
            let mut density = vec![0.; space.n_bins()];
            density[72] = 1.;
            snapshot.observe(&density, 1e-12, 512);
            landscape.harmonic.support = Some(std::sync::Arc::new(snapshot));
            landscape.harmonic.research.relations_weight = 0.8;
            let mut community = test_pop();
            community.apply_action(
                Action::Spawn {
                    origin: None,
                    population_id: 7,
                    ids: vec![70].into(),
                    spec: spawn_spec_with_freq(330.),
                    strategy: None,
                },
                &landscape,
            );
            let voice = &community.voices[0];
            assert!(!voice.effective_control.pitch.leave_self_out);
            assert!(!voice.life.selection_environment);
            assert!(!community.harmonic_rhythm);
            let dt = community.time.hop as f32 / community.time.fs;
            community.advance(64, 0, dt, &landscape);
            let input = community.voices[0].pitch_ctl.loo_input_mut();
            assert_eq!(input.research.relation_source.id, 70);
            assert!(input.research.relations.is_some());
        }

        #[test]
        fn dwell_ownership_requires_matching_id_generation_and_pitch_flag() {
            let mut landscape = runtime_landscape();
            landscape.acoustic.consonance_field_score_eff.fill(0.3);
            landscape.acoustic.perc_habituation_state_scan.fill(0.5);
            let mut community = test_pop();
            let mut spec = spawn_spec_with_freq(330.0);
            spec.control.pitch.research.dwell = 1.0;
            community.apply_action(
                Action::Spawn {
                    origin: None,
                    population_id: 7,
                    ids: crate::scenario::SpawnIds::Assigned(vec![70]),
                    spec,
                    strategy: None,
                },
                &landscape,
            );
            for (id, generation, pitch_exclusion, present, expected_source) in [
                (70, 0, true, true, "self_excluded"),
                (70, 0, false, true, "mixed"),
                (70, 1, true, true, "mixed"),
                (71, 0, true, true, "mixed"),
                (70, 0, true, false, "mixed"),
            ] {
                landscape.ecology.observations.clear();
                if present {
                    landscape
                        .ecology
                        .observations
                        .push(crate::core::stream::loo::Observation {
                            owner: crate::life::owner::voice(id, generation),
                            perception: Some(crate::core::stream::loo::Perception {
                                support: None,
                                h_scan: vec![0.0; landscape.acoustic.space.n_bins()],
                                r_scan: vec![0.0; landscape.acoustic.space.n_bins()],
                                score_scan: vec![1.2; landscape.acoustic.space.n_bins()].into(),
                                onset_habituation_state_scan: None,
                                onset_habituation_end: 0,
                                onset_habituation_known: false,
                            }),
                            power_scan: None,
                            mass_scan: None,
                            level_scan: None,
                        });
                }
                community.update_loo_ownership(&landscape);
                let voice = &mut community.voices[0];
                voice.effective_control.pitch.leave_self_out = pitch_exclusion;
                voice.update_pitch_target(&MeterState::default(), 0.01, &landscape, &[], &[]);
                let record = voice.pitch_ctl.research.dwell_state.unwrap();
                assert_eq!(record.source, expected_source);
                let score = if expected_source == "self_excluded" {
                    0.6
                } else {
                    0.3
                };
                assert!(
                    (record.level - landscape.acoustic.consonance_representation.level(score))
                        .abs()
                        < 1e-6
                );
            }
        }
    }

    use super::*;
    use crate::core::landscape::Landscape;
    use crate::core::log2space::Log2Space;
    use crate::core::timebase::Timebase;
    use crate::life::generator_model::GeneratorModel;
    use crate::life::phonation_engine::{OnsetEvent, OnsetKick, ToneCmd};
    use crate::life::sound::{BodyKind, BodySnapshot};
    use crate::scenario::control::{PhonationGate, PitchMode, VoiceControl};
    use crate::scenario::{Action, LifecycleConfig, SpawnStrategy, VoiceSpec};

    pub(super) fn test_pop() -> Community {
        Community::new(Timebase {
            fs: 48_000.0,
            hop: 64,
        })
    }

    #[test]
    fn released_placements_and_visibility_remain_bounded_by_live_populations() {
        let mut pop = test_pop();
        let landscape = runtime_landscape();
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
        assert_eq!(pop.lifecycle_totals(), (1, 0));
        let mut last = pop.lifecycle_totals();
        for id in 2..66 {
            pop.apply_action(
                Action::Spawn {
                    origin: None,
                    population_id: id,
                    ids: vec![id].into(),
                    spec: spawn_spec_with_freq(330.0),
                    strategy: None,
                },
                &landscape,
            );
            pop.prepare_substep_snapshot(true);
            assert_eq!(pop.populations.len(), 2);
            assert_eq!(pop.advance_scratch.population_visibility.len(), 2);
            pop.apply_action(
                Action::ReleasePopulation {
                    population_id: id,
                    fade_sec: 0.05,
                },
                &landscape,
            );
            pop.cleanup_dead(0, 0.01, false, &landscape);
            assert!(
                pop.populations.contains_key(&id),
                "keep a live fading member"
            );
            force_dead(&mut pop, id);
            pop.cleanup_dead(0, 0.01, false, &landscape);
            assert_eq!(pop.populations.len(), 1);
            assert_eq!(pop.advance_scratch.population_visibility.len(), 1);
            let totals = pop.lifecycle_totals();
            assert_eq!((totals.0 - last.0, totals.1 - last.1), (1, 1));
            last = totals;
        }
    }

    #[test]
    fn empty_unreleased_population_survives_and_can_be_spawned_again() {
        let mut pop = test_pop();
        let landscape = runtime_landscape();
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 7,
                ids: vec![70].into(),
                spec: spawn_spec_with_freq(220.0),
                strategy: None,
            },
            &landscape,
        );
        force_dead(&mut pop, 70);
        pop.cleanup_dead(0, 0.01, false, &landscape);
        assert!(pop.voices.is_empty());
        assert_eq!(pop.populations.len(), 1);
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 7,
                ids: vec![71].into(),
                spec: spawn_spec_with_freq(330.0),
                strategy: None,
            },
            &landscape,
        );
        assert_eq!(pop.populations.len(), 1);
        assert!(pop.voices[0].is_alive());
        assert_eq!(pop.populations[&7].template.control.pitch.freq, 330.0);
        assert_eq!(pop.lifecycle_totals(), (2, 1));
    }

    #[test]
    fn loo_missing_or_wrong_generation_preserves_observed_field() {
        let mut landscape = runtime_landscape();
        let mut community = test_pop();
        community.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 7,
                ids: vec![70].into(),
                spec: spawn_spec_with_freq(330.),
                strategy: None,
            },
            &landscape,
        );
        community.update_loo_ownership(&landscape);
        assert!(
            community.voices[0]
                .pitch_ctl
                .loo_input_mut()
                .exact_score
                .is_none()
        );
        landscape
            .ecology
            .observations
            .push(crate::core::stream::loo::Observation {
                owner: crate::life::owner::voice(70, 0),
                perception: Some(crate::core::stream::loo::Perception {
                    support: None,
                    h_scan: vec![0.; landscape.acoustic.space.n_bins()],
                    r_scan: vec![0.; landscape.acoustic.space.n_bins()],
                    score_scan: vec![0.; landscape.acoustic.space.n_bins()].into(),
                    onset_habituation_state_scan: None,
                    onset_habituation_end: 0,
                    onset_habituation_known: false,
                }),
                power_scan: None,
                mass_scan: None,
                level_scan: None,
            });
        community.update_loo_ownership(&landscape);
        assert!(
            community.voices[0]
                .pitch_ctl
                .loo_input_mut()
                .exact_score
                .is_some()
        );
        landscape.ecology.observations[0].owner.generation = 1;
        community.update_loo_ownership(&landscape);
        assert!(
            community.voices[0]
                .pitch_ctl
                .loo_input_mut()
                .exact_score
                .is_none()
        );
        landscape.ecology.observations.clear();
        community.update_loo_ownership(&landscape);
        assert!(
            community.voices[0]
                .pitch_ctl
                .loo_input_mut()
                .exact_score
                .is_none()
        );
    }

    fn make_dummy_tone_spec() -> crate::life::voice::ToneSpec {
        crate::life::voice::ToneSpec {
            #[cfg(feature = "research")]
            phrase: None,
            participation_onset: false,
            tone_id: 1,
            onset: 0,
            hold_ticks: None,
            freq_hz: 440.0,
            amp: 0.5,
            smoothing_tau_sec: 0.0,
            body: BodySnapshot {
                kind: BodyKind::Sine,
                attack_noise: 0.,
                amp_scale: 1.0,
                brightness: 0.0,
                inharmonic: 0.0,
                spread: 0.0,
                unison: 1,
                motion: 0.0,
                ratios: None,
            },
            render_modulator: crate::life::sound::RenderModulatorSpec::DroneSway {
                phase: 0.0,
                sway_rate: 1.0,
            },
            adsr: None,
        }
    }

    pub(super) fn spawn_spec_with_freq(freq: f32) -> VoiceSpec {
        let mut control = VoiceControl::default();
        control.pitch.freq = freq;
        VoiceSpec {
            control,
            lifecycle: LifecycleConfig::default(),
        }
    }

    pub(super) fn depletion_spawn_spec_with_freq(freq: f32, endurance_sec: f32) -> VoiceSpec {
        let mut spec = spawn_spec_with_freq(freq);
        spec.lifecycle.endurance_sec = Some(endurance_sec);
        spec
    }

    pub(super) fn sustain_spawn_spec_with_freq(freq: f32) -> VoiceSpec {
        let mut control = VoiceControl::default();
        control.pitch.freq = freq;
        VoiceSpec {
            control,
            lifecycle: LifecycleConfig {
                endurance_sec: None,
                recovery_sec: None,
                attack_cost_fraction: Some(0.0),
                attack_recharge_fraction: Some(0.0),
                continuous_recharge_score_low: None,
                continuous_recharge_score_high: None,
                selection_environment: false,
                dissonance_penalty: 0.0,
            },
        }
    }

    /// Like `sustain_spawn_spec_with_freq`, but with an explicit phonation
    /// gate and consonance-viability low bound, for `phonate_when_viable()`
    /// gate-latch tests.
    fn sustain_spawn_spec_with_gate(
        freq: f32,
        gate: crate::scenario::control::PhonationGate,
        viability_low: f32,
    ) -> VoiceSpec {
        let mut control = VoiceControl::default();
        control.pitch.freq = freq;
        control.phonation.gate = gate;
        VoiceSpec {
            control,
            lifecycle: LifecycleConfig {
                endurance_sec: None,
                recovery_sec: None,
                attack_cost_fraction: Some(0.0),
                attack_recharge_fraction: Some(0.0),
                continuous_recharge_score_low: Some(viability_low),
                continuous_recharge_score_high: Some(0.95),
                selection_environment: false,
                dissonance_penalty: 0.0,
            },
        }
    }

    pub(super) fn runtime_landscape() -> Landscape {
        Landscape::new(Log2Space::new(55.0, 1760.0, 24))
    }

    fn crowding_order_landscape() -> Landscape {
        let mut landscape = Landscape::new(Log2Space::new(220.0, 440.0, 96));
        let center_log2 = 330.0f32.log2();
        let width_cents = 50.0f32;
        for (idx, &bin_log2) in landscape.acoustic.space.centers_log2.iter().enumerate() {
            let d_cents = (bin_log2 - center_log2).abs() * 1200.0;
            let score = (-(d_cents * d_cents) / (2.0 * width_cents * width_cents)).exp();
            landscape.acoustic.consonance_field_score[idx] = score;
            landscape.acoustic.consonance_field_level[idx] = score.clamp(0.0, 1.0);
        }
        landscape.rhythm.subdivision.phase = 0.1;
        landscape.rhythm.subdivision.confidence = 1.0;
        landscape
    }

    pub(super) fn peak_bias_landscape() -> Landscape {
        let mut landscape = Landscape::new(Log2Space::new(220.0, 880.0, 96));
        let peak_a_log2 = 330.0f32.log2();
        let peak_b_log2 = 660.0f32.log2();
        let sigma_cents = 35.0f32;
        for (idx, &bin_log2) in landscape.acoustic.space.centers_log2.iter().enumerate() {
            let da = (bin_log2 - peak_a_log2).abs() * 1200.0;
            let db = (bin_log2 - peak_b_log2).abs() * 1200.0;
            let peak_a = 0.85 * (-(da * da) / (2.0 * sigma_cents * sigma_cents)).exp();
            let peak_b = 1.00 * (-(db * db) / (2.0 * sigma_cents * sigma_cents)).exp();
            let score = peak_a.max(peak_b);
            landscape.acoustic.consonance_field_score[idx] = score;
            landscape.acoustic.consonance_field_level[idx] = score.clamp(0.0, 1.0);
            landscape.acoustic.consonance_field_score_eff[idx] = score;
            landscape.acoustic.consonance_field_level_eff[idx] = score.clamp(0.0, 1.0);
        }
        landscape.rhythm.subdivision.phase = 0.1;
        landscape.rhythm.subdivision.confidence = 1.0;
        landscape
    }

    pub(super) fn step_population(
        pop: &mut Community,
        frame: u64,
        dt_sec: f32,
        landscape: &Landscape,
    ) {
        let fs = 48_000.0;
        let samples_per_hop = (fs * dt_sec) as usize;
        pop.advance(samples_per_hop, frame, dt_sec, landscape);
        pop.cleanup_dead(frame, dt_sec, false, landscape);
    }

    pub(super) fn force_dead(pop: &mut Community, id: u64) {
        if let Some(dying) = pop.voices.iter_mut().find(|v| v.id() == id) {
            dying.release.gain = 0.0;
            dying.release.pending = true;
        }
    }

    fn run_single_substep_targets_with_mode(
        order_reversed: bool,
        crowding_strength: f32,
        mode: ControlUpdateMode,
    ) -> Vec<(u64, f32)> {
        let mut pop = test_pop();
        pop.set_seed(101);
        pop.set_control_update_mode(mode);
        let landscape = crowding_order_landscape();
        let mut spec = spawn_spec_with_freq(330.0);
        spec.control.pitch.mode = PitchMode::Free;
        spec.control.pitch.range_oct = 1.5;
        spec.control.pitch.crowding_strength = crowding_strength;
        // Post-Stage-2 crowding samples a literal sigma_cents Gaussian; this width
        // must reach the ~53c-spaced voices for sequential order to matter.
        spec.control.pitch.crowding_sigma_cents = 60.0;
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 66,
                ids: vec![660, 661, 662].into(),
                spec,
                strategy: Some(SpawnStrategy::Linear {
                    start_freq: 320.0,
                    end_freq: 340.0,
                }),
            },
            &landscape,
        );
        for voice in pop.voices.iter_mut() {
            voice.set_accumulated_time_for_test(voice.integration_window());
        }
        if order_reversed {
            pop.voices.reverse();
        }
        pop.advance(64, 0, 1.0, &landscape);
        let mut out: Vec<(u64, f32)> = pop
            .voices
            .iter()
            .map(|v| (v.id(), v.target_pitch_log2()))
            .collect();
        out.sort_by_key(|(id, _)| *id);
        out
    }

    fn run_single_substep_targets(order_reversed: bool, crowding_strength: f32) -> Vec<(u64, f32)> {
        run_single_substep_targets_with_mode(
            order_reversed,
            crowding_strength,
            ControlUpdateMode::SnapshotPhased,
        )
    }

    fn run_cross_population_visibility_trial(
        mode: ControlUpdateMode,
        other_population_visible: bool,
        to_habitat: bool,
    ) -> f32 {
        let mut pop = test_pop();
        pop.set_control_update_mode(mode);
        pop.set_seed(303);
        let landscape = crowding_order_landscape();

        let mut mover_spec = spawn_spec_with_freq(330.0);
        mover_spec.control.pitch.mode = PitchMode::Free;
        mover_spec.control.pitch.range_oct = 1.5;
        mover_spec.control.pitch.crowding_strength = 3.0;
        mover_spec.control.pitch.crowding_sigma_cents = 20.0;

        let mut neighbor_spec = spawn_spec_with_freq(330.0);
        neighbor_spec.control.pitch.mode = PitchMode::Lock;
        neighbor_spec.control.body.routing.to_habitat = to_habitat;

        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 70,
                ids: vec![700].into(),
                spec: mover_spec,
                strategy: None,
            },
            &landscape,
        );
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 71,
                ids: vec![701].into(),
                spec: neighbor_spec,
                strategy: None,
            },
            &landscape,
        );
        pop.apply_action(
            Action::SetPopulationCrowdingTarget {
                population_id: 71,
                same_population_visible: true,
                other_population_visible,
            },
            &landscape,
        );

        for voice in pop.voices.iter_mut() {
            voice.set_accumulated_time_for_test(voice.integration_window());
        }
        pop.advance(64, 0, 1.0, &landscape);

        let mover = pop.voices.iter().find(|v| v.id() == 700).expect("mover");
        (mover.target_pitch_log2() - 330.0f32.log2()).abs()
    }

    #[test]
    fn decide_phase_does_not_mutate_body_or_release_state() {
        let mut pop = test_pop();
        let landscape = runtime_landscape();
        let mut spec = spawn_spec_with_freq(330.0);
        spec.control.pitch.mode = PitchMode::Free;
        spec.control.pitch.range_oct = 0.5;
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 90,
                ids: vec![900].into(),
                spec,
                strategy: None,
            },
            &landscape,
        );

        let voice = pop.voices.first_mut().expect("spawned voice");
        voice.release.gain = 0.37;
        voice.release.pending = true;
        voice.set_accumulated_time_for_test(voice.integration_window());
        let base_before = voice.body.base_freq_hz();
        let release_gain_before = voice.release.gain;
        let release_pending_before = voice.release.pending;
        let rhythms = landscape.rhythm;

        voice.decide_pitch_target(0.05, &rhythms, &landscape, &[], &[]);

        assert_eq!(voice.body.base_freq_hz(), base_before);
        assert_eq!(voice.release.gain, release_gain_before);
        assert_eq!(voice.release.pending, release_pending_before);
    }

    #[test]
    fn neighbor_snapshot_order_independent_without_crowding() {
        let forward = run_single_substep_targets(false, 0.0);
        let reversed = run_single_substep_targets(true, 0.0);
        assert_eq!(forward.len(), reversed.len());
        for ((id_a, pitch_a), (id_b, pitch_b)) in forward.iter().zip(reversed.iter()) {
            assert_eq!(*id_a, *id_b);
            assert!((pitch_a - pitch_b).abs() <= 1e-6);
        }
    }

    #[test]
    fn neighbor_snapshot_order_independent_with_crowding() {
        let forward = run_single_substep_targets(false, 2.0);
        let reversed = run_single_substep_targets(true, 2.0);
        assert_eq!(forward.len(), reversed.len());
        for ((id_a, pitch_a), (id_b, pitch_b)) in forward.iter().zip(reversed.iter()) {
            assert_eq!(*id_a, *id_b);
            assert!((pitch_a - pitch_b).abs() <= 1e-6);
        }
    }

    #[test]
    fn sequential_rotating_updates_are_order_dependent_with_crowding() {
        let forward =
            run_single_substep_targets_with_mode(false, 2.0, ControlUpdateMode::SequentialRotating);
        let reversed =
            run_single_substep_targets_with_mode(true, 2.0, ControlUpdateMode::SequentialRotating);
        assert_eq!(forward.len(), reversed.len());
        let any_diff =
            forward
                .iter()
                .zip(reversed.iter())
                .any(|((id_a, pitch_a), (id_b, pitch_b))| {
                    assert_eq!(*id_a, *id_b);
                    (pitch_a - pitch_b).abs() > 1e-6
                });
        assert!(
            any_diff,
            "sequential rotating updates should react to current-state order under crowding"
        );
    }

    #[test]
    fn cross_population_crowding_follows_target_visibility_policy() {
        for mode in [
            ControlUpdateMode::SnapshotPhased,
            ControlUpdateMode::SequentialRotating,
        ] {
            let hidden = run_cross_population_visibility_trial(mode, false, true);
            let visible = run_cross_population_visibility_trial(mode, true, true);
            let presentation = run_cross_population_visibility_trial(mode, true, false);
            assert!(
                visible > hidden + 1e-6,
                "{mode:?} should avoid a visible habitat neighbor"
            );
            assert_eq!(
                presentation, hidden,
                "{mode:?} should ignore a presentation-only neighbor"
            );
        }
    }

    #[test]
    fn pairwise_split_sign_is_antisymmetric() {
        let ab = Community::pairwise_split_sign(10, 42);
        let ba = Community::pairwise_split_sign(42, 10);
        assert!(ab.abs() > 0.0);
        assert!((ab + ba).abs() <= 1e-6);
    }

    #[test]
    fn reserved_scenario_ids_are_not_reused_by_runtime_spawns() {
        let mut pop = test_pop();
        pop.reserve_runtime_ids_through(12);

        let id = pop.allocate_runtime_id();

        assert_eq!(id, 13);
    }

    #[test]
    fn gate_prediction_only_runs_when_requested() {
        let time = Timebase {
            fs: 48_000.0,
            hop: 512,
        };
        let space = Log2Space::new(55.0, 880.0, 12);
        let landscape = Landscape::new(space.clone());
        let mut world = GeneratorModel::new(time, space.clone());
        let mut pop = Community::new(time);
        for enabled in [false, true] {
            pop.collect_gate_prediction = enabled;
            world.next_gate_tick_est = Some(128);
            world.observe_consonance_field_level(0, vec![0.5; space.n_bins()].into());
            pop.collect_phonation_batches_into(
                &mut world,
                &landscape,
                0,
                &Default::default(),
                &mut Vec::new(),
            );
            assert_eq!(world.last_pred_next_gate().is_some(), enabled);
        }
    }

    #[test]
    fn gate_stats_and_display_include_the_same_hop_endpoint() {
        let time = Timebase {
            fs: 48_000.,
            hop: 512,
        };
        let space = Log2Space::new(55., 880., 12);
        let landscape = Landscape::new(space.clone());
        for (tick, expected) in [(511, true), (512, true), (513, false)] {
            let mut world = GeneratorModel::new(time, space.clone());
            world.next_gate_tick_est = Some(tick);
            world.observe_consonance_field_level(0, vec![0.5; space.n_bins()].into());
            let mut pop = Community::new(time);
            pop.apply_action(
                Action::Spawn {
                    origin: None,
                    population_id: 2,
                    ids: vec![77].into(),
                    spec: spawn_spec_with_freq(440.),
                    strategy: None,
                },
                &landscape,
            );
            pop.collect_phonation_batches_into(
                &mut world,
                &landscape,
                0,
                &Default::default(),
                &mut Vec::new(),
            );
            assert_eq!(pop.last_gate_boundary_in_hop(), Some(expected));
            assert_eq!(pop.last_pred_gate_stats().is_some(), expected);
        }
    }

    #[test]
    fn collect_phonation_batches_into_clears_stale_batch() {
        let time = Timebase {
            fs: 48_000.0,
            hop: 64,
        };
        let space = Log2Space::new(55.0, 880.0, 12);
        let landscape = Landscape::new(space.clone());
        let mut world = GeneratorModel::new(time, space);
        let mut pop = Community::new(time);
        let spec = spawn_spec_with_freq(440.0);
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 2,
                ids: vec![77].into(),
                spec,
                strategy: None,
            },
            &landscape,
        );

        let mut batches = vec![PhonationBatch {
            motion_clock: None,
            motion_update: None,
            body_policy: None,
            source_id: 99,
            source_generation: 0,
            routing: crate::scenario::control::Routing::default(),
            cmds: vec![ToneCmd::On {
                tone_id: 1,
                kick: OnsetKick { strength: 1.0 },
            }],
            tones: vec![make_dummy_tone_spec()],
            onsets: vec![OnsetEvent {
                gate: 0,
                onset_tick: 0,
                strength: 1.0,
            }],
        }];

        let used = pop.collect_phonation_batches_into(
            &mut world,
            &landscape,
            0,
            &Default::default(),
            &mut batches,
        );
        // Voice with default Sustain produces output, stale data is replaced
        assert!(used > 0 || batches[0].cmds.is_empty());
        // Source id is from the actual voice, not the stale 99
        if used > 0 {
            assert_eq!(batches[0].source_id, 77);
            assert_eq!(batches[0].body_policy.unwrap().at, 0);
        }
        let used = pop.collect_phonation_batches_into(
            &mut world,
            &landscape,
            64,
            &Default::default(),
            &mut batches,
        );
        assert_eq!(used, 1);
        assert!(batches[0].onsets.is_empty());
        assert_eq!(batches[0].body_policy.unwrap().at, 64);
    }

    #[test]
    fn when_viable_gate_latch_emits_exactly_one_phonation_gate_open_event() {
        let time = Timebase {
            fs: 48_000.0,
            hop: 64,
        };
        let space = Log2Space::new(55.0, 880.0, 12);
        let mut world = GeneratorModel::new(time, space.clone());
        let mut pop = Community::new(time);
        pop.enable_auto_observe();

        let mut landscape_low = Landscape::new(space.clone());
        landscape_low.acoustic.consonance_field_level.fill(0.0);
        landscape_low.acoustic.consonance_field_level_eff.fill(0.0);
        let mut landscape_high = Landscape::new(space);
        landscape_high.acoustic.consonance_field_level.fill(1.0);
        landscape_high.acoustic.consonance_field_level_eff.fill(1.0);

        let spec = sustain_spawn_spec_with_gate(440.0, PhonationGate::WhenViable, 0.5);
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 9,
                ids: vec![501].into(),
                spec,
                strategy: None,
            },
            &landscape_low,
        );

        let mut batches = Vec::new();
        pop.collect_phonation_batches_into(
            &mut world,
            &landscape_low,
            0,
            &Default::default(),
            &mut batches,
        );
        assert!(
            pop.drain_phonation_gate_open_events().is_empty(),
            "gate stays closed while consonance is below the viability low bound"
        );

        pop.collect_phonation_batches_into(
            &mut world,
            &landscape_high,
            64,
            &Default::default(),
            &mut batches,
        );
        let events = pop.drain_phonation_gate_open_events();
        assert_eq!(events.len(), 1, "exactly one latch-open record");
        assert_eq!(events[0].population_id, 9);
        assert_eq!(events[0].voice_id, 501);

        pop.collect_phonation_batches_into(
            &mut world,
            &landscape_high,
            128,
            &Default::default(),
            &mut batches,
        );
        assert!(
            pop.drain_phonation_gate_open_events().is_empty(),
            "the one-way latch must not re-fire once open"
        );
    }

    #[test]
    fn immediate_gate_never_emits_phonation_gate_open_events() {
        let time = Timebase {
            fs: 48_000.0,
            hop: 64,
        };
        let space = Log2Space::new(55.0, 880.0, 12);
        let mut world = GeneratorModel::new(time, space.clone());
        let mut pop = Community::new(time);
        pop.enable_auto_observe();

        let mut landscape_high = Landscape::new(space);
        landscape_high.acoustic.consonance_field_level.fill(1.0);
        landscape_high.acoustic.consonance_field_level_eff.fill(1.0);

        let spec = sustain_spawn_spec_with_gate(440.0, PhonationGate::Immediate, 0.5);
        pop.apply_action(
            Action::Spawn {
                origin: None,
                population_id: 9,
                ids: vec![502].into(),
                spec,
                strategy: None,
            },
            &landscape_high,
        );

        let mut batches = Vec::new();
        pop.collect_phonation_batches_into(
            &mut world,
            &landscape_high,
            0,
            &Default::default(),
            &mut batches,
        );
        pop.collect_phonation_batches_into(
            &mut world,
            &landscape_high,
            64,
            &Default::default(),
            &mut batches,
        );
        assert!(
            pop.drain_phonation_gate_open_events().is_empty(),
            "Immediate gates start open and never latch, so they never emit"
        );
    }
}

#[cfg(all(test, feature = "profile-alloc"))]
mod allocation_tests;
