use crate::core::meter::MeterAdvance;
use crate::temporal_cognition::capture::{BodyCapture, BodyCaptureSlot};
#[cfg(feature = "research")]
#[path = "schedule_renderer/prototype/active.rs"]
mod prototype;
#[cfg(not(feature = "research"))]
#[path = "schedule_renderer/prototype/inactive.rs"]
mod prototype;

use crate::clock::Instant;
use crate::life::sound::render_prototype::RenderPrototype;
mod room_buses;
#[cfg(test)]
mod site_tests;
#[cfg(test)]
mod strict_tests;
use crate::core::meter::MeterState;
use crate::core::room::RoomStream;
use crate::core::temporal_expectation::{AcousticTemporalExpectation, OwnSoundHistory};
use crate::core::timebase::{Tick, Timebase};
#[cfg(feature = "research")]
use crate::life::own_sequence::{ExecutionKind, ExecutionRecord};
use crate::life::phonation_engine::ToneCmd;
#[cfg(feature = "research")]
use crate::life::phrase_boundary::Receipt;
use crate::life::sound::Tone;
use crate::life::voice::PhonationBatch;
use crate::scenario::control::Routing;
#[cfg(feature = "research")]
use crate::temporal_cognition::harmonic_relations::{
    self,
    runtime::{Record as RelationRecord, Recorder},
};
pub(crate) use room_buses::{RoomStreamCounts, SiteBuses};
#[cfg(feature = "research")]
use std::collections::BTreeMap;
use tracing::debug;

#[derive(Clone, Default)]
#[cfg(feature = "research")]
struct PhraseSource {
    sequence: u64,
    latest_on: Option<(u64, u64)>,
    invalid_sequence: u64,
    overlap_at: Option<Tick>,
}

#[cfg(feature = "research")]
impl PhraseSource {
    #[allow(clippy::too_many_arguments)]
    fn receipt(
        &mut self,
        owner: (u64, u32),
        tone: u64,
        kind: ExecutionKind,
        at: Tick,
        available: Tick,
        hz: Option<f32>,
        origin: &'static str,
        gain: f32,
    ) -> Receipt {
        self.sequence += 1;
        match kind {
            ExecutionKind::On => {
                self.latest_on = Some((tone, self.sequence));
            }
            ExecutionKind::Off => {}
            ExecutionKind::Missing | ExecutionKind::PitchUpdate => {
                self.invalid_sequence = self.sequence
            }
        }
        Receipt {
            reservation: None,
            reaction_applied: false,
            interval_supported: true,
            record: ExecutionRecord {
                voice_id: owner.0,
                generation: owner.1,
                tone_id: tone,
                kind,
                sample: at,
                available_at: available,
                execution_sequence: self.sequence,
                frequency_hz: hz,
                strength: None,
            },
            origin,
            gain,
        }
    }
}

// Ordered so the per-tick mixdown sums tones in a fixed (source_id, tone_id, generation)
// order. HashMap iteration order is process-randomized, which makes the
// non-associative float accumulation below differ run-to-run. The habitat sum
// feeds auditory analysis -> landscape -> pitch decisions, so that drift would make
// the pre-synth ALIFE/landscape computation non-deterministic across renders.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ToneKey {
    source_id: u64,
    tone_id: u64,
    generation: u32,
}

const TONE_POOL_INITIAL_CAP: usize = 64;
const TONE_POOL_RECYCLE_CAP: usize = 128;

/// Sorted tone table preserving deterministic `ToneKey` mixdown order while
/// eliminating per-onset `BTreeMap` node allocations and recycling finished
/// `Tone` buffers (`AnyBackend` vectors and `pending_updates`) in steady state.
struct TonePool {
    active: Vec<(ToneKey, RoutedTone)>,
    free: std::collections::VecDeque<(crate::life::sound::BodySnapshot, Tone)>,
}

impl TonePool {
    fn new() -> Self {
        Self {
            active: Vec::with_capacity(TONE_POOL_INITIAL_CAP),
            free: std::collections::VecDeque::with_capacity(TONE_POOL_INITIAL_CAP),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.active.is_empty()
    }

    #[inline]
    fn len(&self) -> usize {
        self.active.len()
    }

    #[inline]
    fn position(&self, key: &ToneKey) -> Result<usize, usize> {
        self.active.binary_search_by_key(key, |(k, _)| *k)
    }

    #[inline]
    fn contains_key(&self, key: &ToneKey) -> bool {
        self.position(key).is_ok()
    }

    #[inline]
    #[cfg(test)]
    fn get(&self, key: &ToneKey) -> Option<&RoutedTone> {
        self.position(key).ok().map(|i| &self.active[i].1)
    }

    #[inline]
    fn get_mut(&mut self, key: &ToneKey) -> Option<&mut RoutedTone> {
        self.position(key).ok().map(|i| &mut self.active[i].1)
    }

    fn insert(&mut self, key: ToneKey, value: RoutedTone) {
        match self.position(&key) {
            Ok(i) => self.active[i].1 = value,
            Err(i) => self.active.insert(i, (key, value)),
        }
    }

    #[cfg(all(test, feature = "research"))]
    fn remove(&mut self, key: &ToneKey) -> Option<RoutedTone> {
        self.position(key).ok().map(|i| self.active.remove(i).1)
    }

    fn retain_and_recycle(&mut self, mut keep: impl FnMut(&ToneKey, &RoutedTone) -> bool) {
        let mut write = 0;
        let len = self.active.len();
        for read in 0..len {
            let keep_entry = {
                let (key, rt) = &self.active[read];
                keep(key, rt)
            };
            if keep_entry {
                if write != read {
                    self.active.swap(write, read);
                }
                write += 1;
            }
        }
        for (_, rt) in self.active.drain(write..) {
            if let Some(shape) = rt.support_shape {
                // A full cache of past timbres must still admit new ones.
                if self.free.len() == TONE_POOL_RECYCLE_CAP {
                    self.free.pop_front();
                }
                self.free.push_back((shape, rt.tone));
            }
        }
        // Forward compaction writes survivors in their original mix order.
        debug_assert!(self.active.is_sorted_by_key(|(key, _)| *key));
    }

    fn take_recycled(
        &mut self,
        body: &crate::life::sound::BodySnapshot,
    ) -> Option<(crate::life::sound::BodySnapshot, Tone)> {
        let idx = self.free.iter().rposition(|(b, _)| b == body)?;
        self.free.swap_remove_back(idx)
    }

    fn put_recycled(&mut self, body: crate::life::sound::BodySnapshot, tone: Tone) {
        if self.free.len() < TONE_POOL_RECYCLE_CAP {
            self.free.push_back((body, tone));
        }
    }

    #[inline]
    fn iter(&self) -> impl Iterator<Item = (&ToneKey, &RoutedTone)> {
        self.active.iter().map(|(k, v)| (k, v))
    }

    #[cfg(test)]
    #[inline]
    fn iter_mut(&mut self) -> impl Iterator<Item = (&ToneKey, &mut RoutedTone)> {
        self.active.iter_mut().map(|(k, v)| (&*k, v))
    }

    #[inline]
    fn keys(&self) -> impl Iterator<Item = &ToneKey> {
        self.active.iter().map(|(k, _)| k)
    }

    #[inline]
    fn values(&self) -> impl Iterator<Item = &RoutedTone> {
        self.active.iter().map(|(_, v)| v)
    }

    #[inline]
    fn values_mut(&mut self) -> impl Iterator<Item = &mut RoutedTone> {
        self.active.iter_mut().map(|(_, v)| v)
    }

    #[cfg(feature = "research")]
    #[inline]
    fn source_range(&self, source_id: u64) -> std::ops::Range<usize> {
        let start = self
            .active
            .partition_point(|(k, _)| k.source_id < source_id);
        let end = self
            .active
            .partition_point(|(k, _)| k.source_id <= source_id);
        start..end
    }
}

impl<'a> IntoIterator for &'a TonePool {
    type Item = (&'a ToneKey, &'a RoutedTone);
    type IntoIter = std::iter::Map<
        std::slice::Iter<'a, (ToneKey, RoutedTone)>,
        fn(&'a (ToneKey, RoutedTone)) -> (&'a ToneKey, &'a RoutedTone),
    >;

    fn into_iter(self) -> Self::IntoIter {
        self.active.iter().map(|(k, v)| (k, v))
    }
}

impl<'a> IntoIterator for &'a mut TonePool {
    type Item = (&'a ToneKey, &'a mut RoutedTone);
    type IntoIter = std::iter::Map<
        std::slice::IterMut<'a, (ToneKey, RoutedTone)>,
        fn(&'a mut (ToneKey, RoutedTone)) -> (&'a ToneKey, &'a mut RoutedTone),
    >;

    fn into_iter(self) -> Self::IntoIter {
        self.active.iter_mut().map(|(k, v)| (&*k, v))
    }
}

#[cfg(test)]
impl std::ops::Index<&ToneKey> for TonePool {
    type Output = RoutedTone;

    fn index(&self, key: &ToneKey) -> &Self::Output {
        self.get(key).expect("tone key present")
    }
}

struct RoutedTone {
    site_id: u32,
    support_shape: Option<crate::life::sound::BodySnapshot>,
    #[cfg(feature = "research")]
    harmonic_sounding: bool,
    tone: Tone,
    routing: Routing,
    self_slot: Option<usize>,
    body_slot: BodyCaptureSlot,
    source_pcm_slot: Option<usize>,
    loo_slot: Option<usize>,
}

impl RoutedTone {
    #[cfg(feature = "research")]
    fn record_relation(
        &mut self,
        key: ToneKey,
        sample: Tick,
        flags: u8,
        sounding: bool,
        log: &mut ExecutionLog,
    ) {
        if !self.routing.to_habitat {
            return;
        }
        use crate::temporal_cognition::harmonic_relations::{Source, Trajectory, Value};
        let state = self.tone.harmonic_relation_state(sample);
        let source = Source {
            kind: crate::life::owner::VOICE,
            id: key.source_id,
            generation: u64::from(key.generation),
        };
        log.record_relation(RelationRecord {
            sample,
            source: Some(source),
            flags,
            trajectory: Some(Trajectory {
                source,
                pitch: Value::exact(f64::from(state.1.log2())),
                amplitude: Value::exact(f64::from(state.2)),
                timbre: Value::default(),
                articulation: key.tone_id,
                sounding,
            }),
        });
        self.harmonic_sounding = sounding;
    }
}

use crate::core::stream::loo::OwnerKey;
pub(crate) use crate::core::stream::loo::SourcePcm;

/// Index only the slots. Never reorder the PCM buffers or the tone mix.
#[derive(Default)]
struct SourceSlots(Vec<(OwnerKey, usize)>);
impl SourceSlots {
    fn sync(&mut self, sources: &[SourcePcm]) {
        if self.0.len() == sources.len() && self.0.iter().all(|&(key, i)| sources[i].owner == key) {
            return;
        }
        self.0.clear();
        self.0
            .extend(sources.iter().enumerate().map(|(i, s)| (s.owner, i)));
        self.0.sort_unstable_by_key(|&(key, _)| key);
        assert!(
            self.0.windows(2).all(|w| w[0].0 != w[1].0),
            "duplicate source PCM identity"
        );
    }
    fn find(&self, key: OwnerKey) -> Option<usize> {
        self.0
            .binary_search_by_key(&key, |&(owner, _)| owner)
            .ok()
            .map(|i| self.0[i].1)
    }
}

struct SelfSound {
    site_id: u32,
    source_id: u64,
    generation: u32,
    used: bool,
    body: Vec<f32>,
    habitat: Vec<f32>,
    history: OwnSoundHistory,
}

enum SelfSoundSlot {
    Tracked(usize),
    Untracked {
        source_id: u64,
        generation: u32,
        used: bool,
    },
}

pub struct RenderFrame<'a> {
    pub(crate) sites: Option<&'a SiteBuses>,
    pub presentation: &'a [f32],
    pub habitat: &'a [f32],
    pub(crate) stereo: Option<&'a [f32]>,
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub(crate) struct RenderProfile {
    setup_us: f64,
    commands_us: f64,
    samples_us: f64,
    history_us: f64,
    capture_delivery_us: f64,
}

fn profile_lap(checkpoint: &mut Option<Instant>) -> f64 {
    checkpoint.as_mut().map_or(0.0, |previous| {
        let now = Instant::now();
        let elapsed = now.duration_since(*previous).as_secs_f64() * 1_000_000.0;
        *previous = now;
        elapsed
    })
}

pub(crate) struct RestSource {
    pub id: u64,
    pub generation: u32,
    pub quiet_at: Option<Tick>,
    last_done: Tick,
    seen: bool,
    used: bool,
}

pub(crate) struct RoomBuses {
    presentation: RoomStream,
    right: RoomStream,
    right_pcm: Vec<f32>,
    interleaved: Vec<f32>,
    habitat: Option<RoomStream>,
    /// The habitat stream has not run since its dry bus last differed from presentation.
    habitat_follows: bool,
    histories: room_buses::Histories,
}

/// Self execution evidence. The renderer collects it before observer delivery.
#[derive(Default)]
#[cfg(feature = "research")]
pub(crate) struct ExecutionLog {
    pub(crate) phrase: Vec<Receipt>,
    relations: Vec<RelationRecord>,
    relation_overflow: u64,
}

#[cfg(feature = "research")]
impl ExecutionLog {
    fn record_relation(&mut self, record: RelationRecord) {
        if self.relations.len() < harmonic_relations::UMAX {
            self.relations.push(record);
        } else {
            self.relation_overflow += 1;
        }
    }

    fn publish_relations(&mut self, recorder: &Recorder) {
        for record in self.relations.drain(..) {
            recorder.record(record);
        }
        recorder.overflow.fetch_add(
            std::mem::take(&mut self.relation_overflow),
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

pub struct ScheduleRenderer {
    pub(crate) sites: Option<SiteBuses>,
    pub(crate) room: Option<RoomBuses>,
    pub(crate) research: ResearchScheduleRenderer,
    #[cfg(test)]
    pub(crate) harmonic_execution: Option<Vec<(Tick, u64, u64, &'static str, f32)>>,
    pub(crate) rest_sources: Vec<RestSource>,
    pub(crate) prototype: RenderPrototype,
    time: Timebase,
    buf_presentation: Vec<f32>,
    buf_habitat: Vec<f32>,
    pub(crate) loo_pcm: Vec<SourcePcm>,
    loo_slots: SourceSlots,
    source_slots: SourceSlots,
    scratch_rhythms: Vec<MeterState>,
    scratch_pcm: Vec<f32>,
    #[cfg(test)]
    sample_major_oracle: bool,
    tones: TonePool,
    cutoff_tick: Option<Tick>,
    self_sound: Vec<Option<Box<SelfSound>>>,
    self_sound_slots: Vec<Option<SelfSoundSlot>>,
    pub(crate) body_capture: BodyCapture,
    pub(crate) profile: Option<RenderProfile>,
}

#[cfg(feature = "research")]
#[derive(Default)]
pub(crate) struct ResearchScheduleRenderer {
    pub(crate) harmonic_recorder: Option<Recorder>,
    phrase_sources: BTreeMap<(u64, u32), PhraseSource>,
    pub(crate) execution_log: ExecutionLog,
    expression: Option<crate::scenario::expression::Expression>,
    expression_gain: Vec<f32>,
}

#[cfg(not(feature = "research"))]
#[derive(Default)]
pub(crate) struct ResearchScheduleRenderer;

#[cfg(feature = "research")]
impl ResearchScheduleRenderer {
    fn set_expression(
        &mut self,
        expression: Option<crate::scenario::expression::Expression>,
        hop: usize,
    ) {
        self.expression = expression;
        if expression.is_some_and(|e| e.arch > 0.0) {
            self.expression_gain = vec![1.0; hop];
        }
    }

    fn fork_source(&self, source: u64, hop: usize) -> Self {
        let mut fork = Self::default();
        fork.set_expression(self.expression, hop);
        fork.phrase_sources = self
            .phrase_sources
            .iter()
            .filter(|((id, _), _)| *id == source)
            .map(|(key, value)| (*key, value.clone()))
            .collect();
        fork
    }

    fn bind_phrase(
        &mut self,
        tone: &mut Tone,
        spec: &crate::life::voice::ToneSpec,
        source: u64,
        generation: u32,
    ) {
        tone.phrase_state.phrase = spec.phrase;
        if spec.phrase.is_some() {
            self.phrase_sources.entry((source, generation)).or_default();
        }
    }

    fn prepare_expression(&mut self, now: Tick, fs: f32) {
        if let Some(expression) = self.expression.filter(|e| e.arch > 0.0) {
            for (i, gain) in self.expression_gain.iter_mut().enumerate() {
                *gain = expression.gain((now + i as Tick) as f64 / f64::from(fs));
            }
        }
    }

    fn prepare_execution_log(&mut self, tones: &TonePool) {
        // Reserve before synthesis from the accepted commands and live tones.
        // Each phrase tone can emit On, Off, Late and one overlap marker,
        // plus at most one validity receipt per queued pitch update.
        {
            self.execution_log.phrase.clear();
        }
        if !self.phrase_sources.is_empty() {
            let phrase_bound: usize = tones
                .values()
                .map(|rt| rt.tone.phrase_receipt_bound())
                .sum();
            self.execution_log.phrase.reserve(phrase_bound);
        }
        if self.harmonic_recorder.is_some() {
            self.execution_log
                .relations
                .reserve(harmonic_relations::UMAX);
        }
    }

    fn publish_relations(&mut self) {
        if let Some(recorder) = &self.harmonic_recorder {
            self.execution_log.publish_relations(recorder);
        }
    }

    fn observes_phrase(&self) -> bool {
        !self.phrase_sources.is_empty()
    }

    #[cfg(test)]
    fn deliver_phrase_events(&mut self, tones: &mut TonePool, tick: Tick, end: Tick) {
        if self.observes_phrase() {
            self.execute_phrase_events(tones, tick, end);
        }
    }

    fn phrase_slice_end(&mut self, tones: &mut TonePool, first: Tick, end: Tick) -> Tick {
        if !self.observes_phrase() {
            return end;
        }
        self.execute_phrase_events(tones, first, end);
        tones
            .values()
            .map(|rt| rt.tone.next_phrase_event(first, end))
            .min()
            .unwrap_or(end)
    }

    fn apply_expression(&self, range: std::ops::Range<usize>, pcm: &mut [f32]) {
        if !self.expression_gain.is_empty() {
            for (sample, gain) in pcm[range.clone()]
                .iter_mut()
                .zip(&self.expression_gain[range])
            {
                *sample *= gain;
            }
        }
    }

    #[cfg(test)]
    fn modulate_sample(&self, index: usize, sample: f32) -> f32 {
        if self.expression_gain.is_empty() {
            sample
        } else {
            sample * self.expression_gain[index]
        }
    }

    fn tracks_per_tick(&self, rt: &RoutedTone, observe_phrase: bool) -> bool {
        self.harmonic_recorder.is_some()
            || (observe_phrase && rt.tone.phrase_state.phrase.is_some())
    }

    #[allow(clippy::too_many_arguments)]
    fn render_tick(
        &mut self,
        key: ToneKey,
        rt: &mut RoutedTone,
        tick: Tick,
        end: Tick,
        fs: f32,
        dt: f32,
        rhythms: &MeterState,
        observe_phrase: bool,
    ) -> f32 {
        let relation_before = self
            .harmonic_recorder
            .as_ref()
            .map(|_| rt.tone.harmonic_relation_state(tick));
        if rt.tone.phrase_state.phrase.is_none() || !observe_phrase {
            rt.tone.apply_updates_if_due(tick);
        }
        let relation_impulse = relation_before.is_some() && rt.tone.harmonic_impulse_due(tick);
        let sample = rt.tone.render_tick(tick, fs, dt, rhythms);
        if let Some(before) = relation_before
            && rt.routing.to_habitat
        {
            use crate::temporal_cognition::harmonic_relations::{OFFSET, ONSET};
            let after = rt.tone.harmonic_relation_state(tick);
            let flags = (u8::from((!before.0 || relation_impulse) && after.0) * ONSET)
                | (u8::from(rt.harmonic_sounding && !after.3) * OFFSET);
            if flags != 0 || (after.3 && tick + 1 == end) {
                rt.record_relation(
                    key,
                    if flags != 0 { tick } else { end },
                    flags,
                    after.3,
                    &mut self.execution_log,
                );
            }
        }
        sample
    }

    fn execute_phrase_events(&mut self, tones: &mut TonePool, at: Tick, available: Tick) {
        // Off and validity changes precede all same-sample On events.
        for (key, rt) in &mut *tones {
            let tone = &mut rt.tone;
            if tone.phrase_state.phrase.is_none() {
                continue;
            }
            tone.apply_updates_if_due(at);
            let owner = (key.source_id, key.generation);
            let Some(source) = self.phrase_sources.get_mut(&owner) else {
                continue;
            };
            if tone.phrase_state.phrase_pitch_changed {
                tone.phrase_state.phrase_pitch_changed = false;
                self.execution_log.phrase.push(source.receipt(
                    owner,
                    key.tone_id,
                    ExecutionKind::PitchUpdate,
                    at,
                    available,
                    None,
                    "executed_pitch_update",
                    1.,
                ));
            }
            if tone.phrase_state.phrase_on
                && !tone.phrase_state.phrase_off
                && at >= tone.phrase_release()
            {
                tone.phrase_state.phrase_off = true;
                self.execution_log.phrase.push(source.receipt(
                    owner,
                    key.tone_id,
                    ExecutionKind::Off,
                    at,
                    available,
                    None,
                    tone.phrase_state.phrase_off_origin,
                    tone.phrase_state.phrase_gain,
                ));
            }
        }
        for (owner, source) in &mut self.phrase_sources {
            let count = tones
                .iter()
                .filter(|(key, rt)| {
                    key.source_id == owner.0
                        && key.generation == owner.1
                        && rt.tone.phrase_state.phrase.is_some()
                        && !rt.tone.phrase_state.phrase_on
                        && rt.tone.phrase_start_due(at)
                })
                .count();
            let held = tones.iter().any(|(key, rt)| {
                key.source_id == owner.0
                    && key.generation == owner.1
                    && rt.tone.phrase_state.phrase_on
                    && !rt.tone.phrase_state.phrase_off
            });
            if count > 1 || (count > 0 && held) {
                source.overlap_at = Some(at);
                self.execution_log.phrase.push(source.receipt(
                    *owner,
                    0,
                    ExecutionKind::Missing,
                    at,
                    available,
                    None,
                    "overlapping_or_simultaneous_on",
                    1.,
                ));
            }
        }
        for (key, rt) in &mut *tones {
            let tone = &mut rt.tone;
            if tone.phrase_state.phrase_on || !tone.phrase_start_due(at) {
                continue;
            }
            let onset = tone.onset();
            let supported_hz = tone.phrase_pitch();
            let Some(phrase) = &mut tone.phrase_state.phrase else {
                continue;
            };
            let owner = (key.source_id, key.generation);
            let Some(source) = self.phrase_sources.get_mut(&owner) else {
                continue;
            };
            if at != onset {
                self.execution_log.phrase.push(source.receipt(
                    owner,
                    key.tone_id,
                    ExecutionKind::Missing,
                    at,
                    available,
                    None,
                    "late_execution",
                    1.,
                ));
            }
            let interval_supported = supported_hz.is_some() && source.overlap_at != Some(at);
            let reservation = phrase.reservation.take();
            let reaction_applied = reservation.is_some_and(|r| {
                interval_supported
                    && r.voice == owner.0
                    && r.generation == owner.1
                    && r.tone == key.tone_id
                    && at >= r.known
                    && at < r.expires
                    && source.latest_on == Some((r.confirming_tone, r.confirming_seq))
                    && source.invalid_sequence <= r.confirming_seq
            });
            if reaction_applied {
                tone.phrase_state.phrase_gain = reservation.unwrap().gain;
            }
            tone.phrase_state.phrase_on = true;
            let mut receipt = source.receipt(
                owner,
                key.tone_id,
                ExecutionKind::On,
                at,
                available,
                supported_hz,
                "renderer_on",
                tone.phrase_state.phrase_gain,
            );
            receipt.interval_supported = interval_supported;
            receipt.reservation = reservation;
            receipt.reaction_applied = reaction_applied;
            self.execution_log.phrase.push(receipt);
        }
    }
}

#[cfg(not(feature = "research"))]
impl ResearchScheduleRenderer {
    #[inline(always)]
    fn fork_source(&self, _: u64, _: usize) -> Self {
        Self
    }

    #[inline(always)]
    fn bind_phrase(&mut self, _: &mut Tone, _: &crate::life::voice::ToneSpec, _: u64, _: u32) {}

    #[inline(always)]
    fn prepare_expression(&mut self, _: Tick, _: f32) {}

    #[inline(always)]
    fn prepare_execution_log(&mut self, _: &TonePool) {}

    #[inline(always)]
    fn publish_relations(&mut self) {}

    #[inline(always)]
    fn observes_phrase(&self) -> bool {
        false
    }

    #[cfg(test)]
    #[inline(always)]
    fn deliver_phrase_events(&mut self, _: &mut TonePool, _: Tick, _: Tick) {}

    #[inline(always)]
    fn phrase_slice_end(&mut self, _: &mut TonePool, _: Tick, end: Tick) -> Tick {
        end
    }

    #[inline(always)]
    fn apply_expression(&self, _: std::ops::Range<usize>, _: &mut [f32]) {}

    #[cfg(test)]
    #[inline(always)]
    fn modulate_sample(&self, _: usize, sample: f32) -> f32 {
        sample
    }

    #[inline(always)]
    fn tracks_per_tick(&self, _: &RoutedTone, _: bool) -> bool {
        false
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn render_tick(
        &mut self,
        _: ToneKey,
        rt: &mut RoutedTone,
        tick: Tick,
        _: Tick,
        fs: f32,
        dt: f32,
        rhythms: &MeterState,
        _: bool,
    ) -> f32 {
        rt.tone.apply_updates_if_due(tick);
        rt.tone.render_tick(tick, fs, dt, rhythms)
    }
}

impl ScheduleRenderer {
    pub(crate) fn prepare_rest_sources(&mut self, sources: impl Iterator<Item = (u64, u32)>) {
        for source in &mut self.rest_sources {
            source.used = false;
        }
        for (id, generation) in sources {
            if let Some(source) = self
                .rest_sources
                .iter_mut()
                .find(|s| s.id == id && s.generation == generation)
            {
                source.used = true;
            } else {
                self.rest_sources.push(RestSource {
                    id,
                    generation,
                    quiet_at: None,
                    last_done: 0,
                    seen: false,
                    used: true,
                });
            }
        }
        self.rest_sources.retain(|s| s.used);
    }

    fn update_rest_completion(&mut self, now: Tick) {
        for source in &mut self.rest_sources {
            let mut live = false;
            for (key, routed) in &self.tones {
                if key.source_id == source.id && key.generation == source.generation {
                    source.seen = true;
                    if routed.tone.is_done(now) {
                        let end = routed.tone.end_tick();
                        source.last_done =
                            source
                                .last_done
                                .max(if end == Tick::MAX { now } else { end });
                    } else {
                        live = true;
                    }
                }
            }
            source.quiet_at = (source.seen && !live).then_some(source.last_done);
        }
    }

    pub fn new(time: Timebase) -> Self {
        Self {
            room: None,
            sites: None,
            research: Default::default(),
            #[cfg(test)]
            harmonic_execution: None,

            rest_sources: Vec::new(),
            prototype: Default::default(),
            time,
            buf_presentation: vec![0.0; time.hop],
            buf_habitat: vec![0.0; time.hop],
            loo_pcm: Vec::new(),
            loo_slots: SourceSlots::default(),
            source_slots: SourceSlots::default(),
            scratch_rhythms: vec![MeterState::default(); time.hop],
            scratch_pcm: vec![0.0; time.hop],
            #[cfg(test)]
            sample_major_oracle: false,
            tones: TonePool::new(),
            cutoff_tick: None,
            self_sound: Vec::new(),
            self_sound_slots: Vec::new(),
            body_capture: Default::default(),
            profile: None,
        }
    }

    /// Copy only one actor's current sounding state for an offline forward model.
    /// The caller must resume at the next unrendered tick. Future commands and rhythm
    /// changes are supplied explicitly, never borrowed from other actors' state.
    /// Used by examples/action_prediction.rs; cloning allocates and is not an RT path.
    pub fn fork_source(&self, source_id: u64) -> Self {
        let mut fork = Self::new(self.time);
        fork.research = self.research.fork_source(source_id, self.time.hop);
        fork.prototype = self.prototype;
        fork.cutoff_tick = self.cutoff_tick;
        fork.tones.active = self
            .tones
            .iter()
            .filter(|(key, _)| key.source_id == source_id)
            .map(|(key, routed)| {
                (
                    *key,
                    RoutedTone {
                        support_shape: routed.support_shape.clone(),
                        #[cfg(feature = "research")]
                        harmonic_sounding: false,
                        tone: routed.tone.clone(),
                        routing: routed.routing,
                        site_id: routed.site_id,
                        self_slot: None,
                        body_slot: Default::default(),
                        source_pcm_slot: None,
                        loo_slot: None,
                    },
                )
            })
            .collect();
        fork
    }

    #[cfg(test)]
    pub(crate) fn prepare_self_sound(
        &mut self,
        ids: impl Iterator<Item = (u64, u32, u32)>,
        now: Tick,
        observer: &AcousticTemporalExpectation,
    ) {
        self.prepare_self_sound_with_tracking(
            ids.map(|(id, generation, site_id)| (id, generation, site_id, true)),
            now,
            observer,
        );
    }

    pub(crate) fn prepare_self_sound_with_tracking(
        &mut self,
        ids: impl Iterator<Item = (u64, u32, u32, bool)>,
        now: Tick,
        observer: &AcousticTemporalExpectation,
    ) {
        if self.time.fs < 50.0 {
            return;
        }
        for sound in self.self_sound.iter_mut().flatten() {
            sound.used = false;
        }
        for slot in self.self_sound_slots.iter_mut().flatten() {
            if let SelfSoundSlot::Untracked { used, .. } = slot {
                *used = false;
            }
        }
        for (id, generation, site_id, track) in ids {
            if track {
                if let Some(sound) = self
                    .self_sound
                    .iter_mut()
                    .flatten()
                    .find(|sound| sound.source_id == id && sound.generation == generation)
                {
                    sound.used = true;
                    continue;
                }
                debug_assert!(
                    self.tones
                        .keys()
                        .all(|key| key.source_id != id || key.generation != generation),
                    "self tracking must start before this source sounds"
                );
                let sound = Box::new(SelfSound {
                    site_id,
                    source_id: id,
                    generation,
                    used: true,
                    body: vec![0.0; self.time.hop],
                    habitat: vec![0.0; self.time.hop],
                    history: self.sites.as_ref().map_or_else(
                        || OwnSoundHistory::new(observer, now),
                        |s| s.birth_energy(site_id).newborn(now),
                    ),
                });
                let slot = if let Some(slot) = self.self_sound.iter().position(Option::is_none) {
                    self.self_sound[slot] = Some(sound);
                    slot
                } else {
                    self.self_sound.push(Some(sound));
                    self.self_sound.len() - 1
                };
                let entry = SelfSoundSlot::Tracked(slot);
                if let Some(u_slot) = self.self_sound_slots.iter().position(Option::is_none) {
                    self.self_sound_slots[u_slot] = Some(entry);
                } else {
                    self.self_sound_slots.push(Some(entry));
                }
                for (key, tone) in &mut self.tones {
                    if key.source_id == id && key.generation == generation {
                        tone.self_slot = Some(slot);
                    }
                }
            } else {
                if let Some(SelfSoundSlot::Untracked { used, .. }) = self
                    .self_sound_slots
                    .iter_mut()
                    .flatten()
                    .find(|entry| match entry {
                        SelfSoundSlot::Untracked {
                            source_id,
                            generation: g,
                            ..
                        } => *source_id == id && *g == generation,
                        SelfSoundSlot::Tracked(_) => false,
                    })
                {
                    *used = true;
                    continue;
                }
                crate::core::history_prediction::advance_observer_phase();
                let entry = SelfSoundSlot::Untracked {
                    source_id: id,
                    generation,
                    used: true,
                };
                if let Some(u_slot) = self.self_sound_slots.iter().position(Option::is_none) {
                    self.self_sound_slots[u_slot] = Some(entry);
                } else {
                    self.self_sound_slots.push(Some(entry));
                }
            }
        }
        for entry in &mut self.self_sound_slots {
            let retire = match entry.as_ref() {
                Some(SelfSoundSlot::Tracked(slot)) => self.self_sound[*slot]
                    .as_ref()
                    .is_none_or(|sound| !sound.used),
                Some(SelfSoundSlot::Untracked { used, .. }) => !*used,
                None => false,
            };
            if retire {
                *entry = None;
            }
        }
        for (slot, sound) in self.self_sound.iter_mut().enumerate() {
            if sound.as_ref().is_some_and(|sound| !sound.used) {
                for tone in self.tones.values_mut() {
                    if tone.self_slot == Some(slot) {
                        tone.self_slot = None;
                    }
                }
                *sound = None;
            }
        }
    }

    pub(crate) fn restart_self_histories(
        &mut self,
        observer: &AcousticTemporalExpectation,
        now: Tick,
    ) {
        if self.self_sound_slots.is_empty() {
            for sound in self.self_sound.iter_mut().flatten() {
                sound.history = self.sites.as_ref().map_or_else(
                    || OwnSoundHistory::new(observer, now),
                    |s| s.birth_energy(sound.site_id).newborn(now),
                );
            }
            return;
        }
        // Walk the unified slot table so observer phases advance in the exact baseline order.
        for entry in self.self_sound_slots.iter().flatten() {
            match entry {
                SelfSoundSlot::Tracked(slot) => {
                    if let Some(sound) = self.self_sound[*slot].as_mut() {
                        sound.history = self.sites.as_ref().map_or_else(
                            || OwnSoundHistory::new(observer, now),
                            |s| s.birth_energy(sound.site_id).newborn(now),
                        );
                    }
                }
                SelfSoundSlot::Untracked { .. } => {
                    crate::core::history_prediction::advance_observer_phase();
                }
            }
        }
    }

    pub(crate) fn receive_site_buffers(
        &mut self,
        now: Tick,
        pop: &crate::life::community::Community,
        recycled: Vec<crate::core::stream::loo::SitePcm>,
    ) {
        if let Some(sites) = &mut self.sites {
            if sites.full.is_empty() {
                sites.full = recycled;
            }
            sites.retain_readers(now, pop, |id| {
                self.self_sound.iter().flatten().any(|s| s.site_id == id)
            });
        }
    }

    pub(crate) fn self_sound_history(
        &mut self,
        source_id: u64,
        generation: u32,
    ) -> Option<&mut OwnSoundHistory> {
        self.self_sound
            .iter_mut()
            .flatten()
            .find(|sound| sound.source_id == source_id && sound.generation == generation)
            .map(|sound| &mut sound.history)
    }

    pub(crate) fn drain_prediction_errors(
        &mut self,
        mut emit: impl FnMut(
            u64,
            u64,
            u64,
            usize,
            &crate::core::history_prediction::PredictionErrorTotals,
        ),
    ) {
        for sound in self.self_sound.iter_mut().flatten() {
            if let Some((from, through, window, errors)) = sound.history.take_prediction_errors() {
                emit(sound.source_id, from, through, window, &errors);
            }
        }
    }

    pub fn render(
        &mut self,
        phonation_batches: &[PhonationBatch],
        now: Tick,
        rhythms: &MeterState,
    ) -> Result<RenderFrame<'_>, String> {
        self.render_with_prediction_matches(phonation_batches, now, rhythms, |_, _, _, _| {})
    }

    pub(crate) fn render_with_prediction_matches(
        &mut self,
        phonation_batches: &[PhonationBatch],
        now: Tick,
        rhythms: &MeterState,
        emit: impl FnMut(u64, u64, usize, &crate::core::history_prediction::PredictionMatch<'_>),
    ) -> Result<RenderFrame<'_>, String> {
        self.render_with_source_pcm(
            phonation_batches,
            now,
            rhythms,
            &mut [],
            std::iter::empty(),
            emit,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_with_source_pcm<'p>(
        &mut self,
        phonation_batches: &[PhonationBatch],
        now: Tick,
        rhythms: &MeterState,
        sources: &mut [SourcePcm],
        placed: impl Iterator<Item = &'p mut dyn super::placed::PlacedSource>,
        mut emit: impl FnMut(u64, u64, usize, &crate::core::history_prediction::PredictionMatch<'_>),
    ) -> Result<RenderFrame<'_>, String> {
        for source in &mut self.loo_pcm {
            source.habitat.fill(0.);
        }
        for source in sources.iter_mut() {
            assert_eq!(source.habitat.len(), self.time.hop, "source PCM hop length");
            source.habitat.fill(0.);
        }
        self.source_slots.sync(sources);
        self.loo_slots.sync(&self.loo_pcm);
        self.retire_prototype_sources(now);
        let mut checkpoint = self.profile.as_ref().map(|_| Instant::now());
        self.profile = self.profile.map(|_| RenderProfile::default());
        let hop = self.time.hop;
        #[cfg(feature = "native")]
        self.body_capture.begin(now);

        if self.buf_presentation.len() != hop {
            self.buf_presentation.resize(hop, 0.0);
        }
        if self.buf_habitat.len() != hop {
            self.buf_habitat.resize(hop, 0.0);
        }
        self.buf_presentation.fill(0.0);
        self.buf_habitat.fill(0.0);
        if let Some(sites) = &mut self.sites {
            sites.clear();
        }
        for sound in self.self_sound.iter_mut().flatten() {
            sound.body.fill(0.0);
            sound.habitat.fill(0.0);
        }

        let fs = self.time.fs;
        if fs <= 0.0 {
            return Ok(RenderFrame {
                sites: self.sites.as_ref(),
                presentation: &self.buf_presentation,
                stereo: None,
                habitat: &self.buf_habitat,
            });
        }

        // Normal runtime aligns the shared observer before decisions. A caller
        // restarting the renderer directly has no pre-gap external observation.
        if self
            .room
            .as_ref()
            .is_some_and(|room| room.discontinuous(now))
            && self
                .self_sound
                .iter()
                .flatten()
                .any(|s| s.history.next_frame() != now)
        {
            let mut observer =
                AcousticTemporalExpectation::new(fs as u32).expect("self-sound observation rate");
            observer.align_to(now);
            self.restart_self_histories(&observer, now);
        }

        if let Some(room) = &mut self.room {
            room.start_hop(now, hop);
            if room.habitat.is_some() {
                room.histories
                    .bind_readers(now, &self.self_sound, &self.loo_pcm, sources)?;
            }
        }

        self.update_rest_completion(now);
        self.tones
            .retain_and_recycle(|_, rt| rt.tone.active_at(now));

        let end = now.saturating_add(hop as Tick);
        self.research.prepare_expression(now, fs);
        let rhythms = *rhythms;
        let setup_us = profile_lap(&mut checkpoint);
        self.apply_phonation_batches(phonation_batches, now);
        #[cfg(all(test, feature = "native", feature = "loo-diagnostic"))]
        if now == 4608
            && let Ok(owner) = std::env::var("ROOM_CUE_OWNER")
        {
            use crate::life::sound::{BodyKind, RenderModulatorSpec, ToneAdsr};
            let mut cue = tests::outcome_batch(BodyKind::Sine);
            cue.source_id = owner.parse().unwrap();
            cue.source_generation = self
                .self_sound
                .iter()
                .flatten()
                .find(|v| v.source_id == cue.source_id)
                .expect("live cue owner")
                .generation;
            let spec = &mut cue.tones[0];
            spec.tone_id = u64::MAX - 1;
            spec.onset = 4800;
            spec.hold_ticks = Some(19200);
            spec.freq_hz = 466.;
            spec.amp = 0.14;
            spec.adsr = Some(ToneAdsr {
                attack_sec: 0.005,
                decay_sec: 0.01,
                sustain_level: 1.,
                release_sec: 0.04,
            });
            spec.render_modulator = RenderModulatorSpec::Unmodulated;
            let id = spec.tone_id;
            if let ToneCmd::On { tone_id, .. } = &mut cue.cmds[0] {
                *tone_id = id;
            }
            cue.cmds.push(ToneCmd::Off {
                tone_id: id,
                off_tick: 24000,
            });
            eprintln!(
                "cue owner={} generation={} on=4800 off=24000",
                cue.source_id, cue.source_generation
            );
            self.apply_phonation_batches(&[cue], now);
        }
        for (key, tone) in &mut self.tones {
            let owner = crate::life::owner::voice(key.source_id, key.generation);
            tone.source_pcm_slot = self.source_slots.find(owner);
            tone.loo_slot = self.loo_slots.find(owner);
        }
        let commands_us = profile_lap(&mut checkpoint);
        self.research.prepare_execution_log(&self.tones);
        #[cfg(test)]
        let use_oracle = self.sample_major_oracle;
        #[cfg(not(test))]
        let use_oracle = false;
        if !use_oracle {
            self.render_block_major(now, end, rhythms, sources);
        }
        #[cfg(test)]
        if use_oracle {
            self.render_sample_major_oracle(now, end, rhythms, sources);
        }
        self.research.publish_relations();
        // Before the self-sound history reads the habitat bus: Voices hear placed
        // sources as external.
        for source in placed {
            if let Some(sites) = &mut self.sites {
                let site = &mut sites.dry[source.site_id() as usize];
                source.render_add(&mut site.presentation, &mut site.habitat);
            } else {
                source.render_add(&mut self.buf_presentation, &mut self.buf_habitat);
            }
            let owner = source.owner();
            if let Some(slot) = self.loo_slots.find(owner) {
                self.loo_pcm[slot]
                    .habitat
                    .copy_from_slice(source.own_habitat_pcm());
            }
        }
        #[cfg(all(test, feature = "native", feature = "loo-diagnostic"))]
        crate::runtime::room_performance::observe_dry(now, &self.buf_habitat, &self.loo_pcm);
        if let Some(sites) = &mut self.sites {
            sites.mix(
                self.room.as_mut(),
                &mut self.buf_presentation,
                &mut self.buf_habitat,
                &mut self.scratch_pcm,
            );
        } else if let Some(room) = &mut self.room {
            room.process_buses(
                &mut self.buf_presentation,
                &mut self.buf_habitat,
                &mut self.scratch_pcm,
            );
        }
        if let Some(room) = &mut self.room
            && room.strict()
        {
            room.histories
                .process(now, &mut self.self_sound, &mut self.loo_pcm, sources)?;
        }
        #[cfg(all(test, feature = "native", feature = "loo-diagnostic"))]
        if crate::runtime::room_performance::oracle::active() {
            assert!(!use_oracle && self.room.as_ref().unwrap().habitat.is_some());
            crate::runtime::room_performance::oracle::wet(now, &self.buf_habitat, &self.loo_pcm);
            if crate::runtime::room_performance::oracle::waveform() {
                for own in self.self_sound.iter_mut().flatten() {
                    crate::runtime::room_performance::oracle::copy(
                        (own.source_id, own.generation),
                        &mut own.habitat,
                    );
                }
                for own in self.loo_pcm.iter_mut().chain(sources.iter_mut()) {
                    if own.request.diagnostic {
                        crate::runtime::room_performance::oracle::copy(
                            (own.owner.id, own.owner.generation),
                            &mut own.habitat,
                        );
                    }
                }
            }
        }
        self.update_rest_completion(end);
        let samples_us = profile_lap(&mut checkpoint);

        for sound in self.self_sound.iter_mut().flatten() {
            sound.history.process(
                now,
                &sound.body,
                &sound.habitat,
                self.sites
                    .as_ref()
                    .map_or(self.buf_habitat.as_slice(), |s| s.local(sound.site_id)),
                |start, window, matched| emit(sound.source_id, start, window, matched),
            );
        }
        if let Some(sites) = &mut self.sites {
            sites.advance_energy(now);
            for source in self.loo_pcm.iter_mut().chain(sources.iter_mut()) {
                for (own, full) in source.habitat.iter_mut().zip(sites.local(source.site_id)) {
                    *own = *full - *own;
                }
            }
        }
        let history_us = profile_lap(&mut checkpoint);

        #[cfg(feature = "native")]
        self.body_capture.end();
        let capture_delivery_us = profile_lap(&mut checkpoint);
        if let Some(profile) = self.profile.as_mut() {
            *profile = RenderProfile {
                setup_us,
                commands_us,
                samples_us,
                history_us,
                capture_delivery_us,
            };
        }
        Ok(RenderFrame {
            sites: self.sites.as_ref(),
            stereo: self.room.as_ref().map(|r| r.interleaved.as_slice()),
            presentation: &self.buf_presentation,
            habitat: &self.buf_habitat,
        })
    }

    fn render_block_major(
        &mut self,
        now: Tick,
        end: Tick,
        rhythms: MeterState,
        sources: &mut [SourcePcm],
    ) {
        let fs = self.time.fs;
        let dt = 1.0 / fs;
        let observe_phrase = self.research.observes_phrase();
        let samples = (end - now) as usize;
        let mut sample_rhythms = rhythms;
        for rhythm in &mut self.scratch_rhythms[..samples] {
            *rhythm = sample_rhythms;
            sample_rhythms.advance_in_place(dt);
        }
        let mut first = now;
        while first < end {
            let limit = self.research.phrase_slice_end(&mut self.tones, first, end);
            let range = (first - now) as usize..(limit - now) as usize;
            // Each sample still accumulates in ToneKey order, starting from zero.
            #[allow(clippy::for_kv_map)] // The test-only execution observer uses the key.
            for (_key, rt) in &mut self.tones {
                #[cfg(test)]
                let allow_steady_slice = self.harmonic_execution.is_none()
                    && !self.research.tracks_per_tick(rt, observe_phrase);
                #[cfg(not(test))]
                let allow_steady_slice = !self.research.tracks_per_tick(rt, observe_phrase);
                if !allow_steady_slice
                    || !rt.tone.render_steady_slice(
                        first,
                        dt,
                        &self.scratch_rhythms[range.clone()],
                        &mut self.scratch_pcm[range.clone()],
                    )
                {
                    for (idx, sample) in self.scratch_pcm[range.clone()].iter_mut().enumerate() {
                        let tick = first + idx as Tick;
                        #[cfg(test)]
                        let before = rt.tone.harmonic_execution_state();
                        *sample = self.research.render_tick(
                            *_key,
                            rt,
                            tick,
                            end,
                            fs,
                            dt,
                            &self.scratch_rhythms[range.start + idx],
                            observe_phrase,
                        );
                        #[cfg(test)]
                        if let Some(trace) = &mut self.harmonic_execution {
                            let after = rt.tone.harmonic_execution_state();
                            if before.1.to_bits() != after.1.to_bits() {
                                trace.push((
                                    tick,
                                    _key.source_id,
                                    _key.tone_id,
                                    "pitch_update",
                                    after.1,
                                ));
                            }
                            if before.0 && tick == rt.tone.phrase_release() {
                                trace.push((tick, _key.source_id, _key.tone_id, "off", after.1));
                            }
                            if !before.0 && after.0 {
                                trace.push((tick, _key.source_id, _key.tone_id, "on", after.1));
                            }
                        }
                    }
                }
                self.research
                    .apply_expression(range.clone(), &mut self.scratch_pcm);
                let pcm = &self.scratch_pcm[range.clone()];
                #[cfg(all(test, feature = "native", feature = "loo-diagnostic"))]
                if !observe_phrase
                    && rt.routing.to_habitat
                    && (rt.loo_slot.is_some()
                        || rt.self_slot.is_some()
                        || rt.source_pcm_slot.is_some())
                {
                    crate::runtime::room_performance::oracle::tone(
                        (_key.source_id, _key.generation, _key.tone_id),
                        first,
                        pcm,
                        rt.tone.onset(),
                        rt.tone.phrase_release(),
                        rt.tone.end_tick(),
                    );
                }
                #[cfg(all(test, feature = "native", feature = "loo-diagnostic"))]
                if !observe_phrase
                    && rt.routing.to_habitat
                    && crate::runtime::room_performance::oracle::mode() == "census"
                {
                    crate::runtime::room_performance::oracle::count_pcm(
                        (_key.source_id, _key.generation),
                        first,
                        pcm,
                    );
                }
                self.body_capture
                    .record_block(&rt.body_slot, range.start, pcm, rt.routing);
                if let Some(slot) = rt.self_slot {
                    let sound = self.self_sound[slot]
                        .as_mut()
                        .expect("active self-sound slot");
                    for (out, sample) in sound.body[range.clone()].iter_mut().zip(pcm) {
                        *out += sample;
                    }
                    if rt.routing.to_habitat {
                        for (out, sample) in sound.habitat[range.clone()].iter_mut().zip(pcm) {
                            *out += sample;
                        }
                    }
                }
                let (presentation, habitat) = if let Some(sites) = &mut self.sites {
                    let site = &mut sites.dry[rt.site_id as usize];
                    (&mut site.presentation, &mut site.habitat)
                } else {
                    (&mut self.buf_presentation, &mut self.buf_habitat)
                };
                if rt.routing.to_presentation {
                    for (out, sample) in presentation[range.clone()].iter_mut().zip(pcm) {
                        *out += sample;
                    }
                }
                if rt.routing.to_habitat {
                    for (out, sample) in habitat[range.clone()].iter_mut().zip(pcm) {
                        *out += sample;
                    }
                    if let Some(slot) = rt.loo_slot {
                        for (out, sample) in self.loo_pcm[slot].habitat[range.clone()]
                            .iter_mut()
                            .zip(pcm)
                        {
                            *out += sample;
                        }
                    }
                    if let Some(slot) = rt.source_pcm_slot {
                        for (out, sample) in
                            sources[slot].habitat[range.clone()].iter_mut().zip(pcm)
                        {
                            *out += sample;
                        }
                    }
                }
            }
            first = limit;
        }
    }

    #[cfg(test)]
    fn render_sample_major_oracle(
        &mut self,
        now: Tick,
        end: Tick,
        mut rhythms: MeterState,
        sources: &mut [SourcePcm],
    ) {
        let fs = self.time.fs;
        let dt = 1.0 / fs;
        for tick in now..end {
            self.research
                .deliver_phrase_events(&mut self.tones, tick, end);
            let idx = (tick - now) as usize;
            let mut acc_presentation = 0.0f32;
            let mut acc_habitat = 0.0f32;
            for (_key, rt) in &mut self.tones {
                let sample = self
                    .research
                    .render_tick(*_key, rt, tick, end, fs, dt, &rhythms, true);
                let sample = self.research.modulate_sample(idx, sample);

                self.body_capture
                    .record_sample(&rt.body_slot, idx, sample, rt.routing);
                if let Some(slot) = rt.self_slot {
                    let sound = self.self_sound[slot]
                        .as_mut()
                        .expect("active self-sound slot");
                    sound.body[idx] += sample;
                    if rt.routing.to_habitat {
                        sound.habitat[idx] += sample;
                    }
                }
                let (p, h) = if let Some(sites) = &mut self.sites {
                    let site = &mut sites.dry[rt.site_id as usize];
                    (&mut site.presentation[idx], &mut site.habitat[idx])
                } else {
                    (&mut acc_presentation, &mut acc_habitat)
                };
                if rt.routing.to_presentation {
                    *p += sample;
                }
                if rt.routing.to_habitat {
                    *h += sample;
                    if let Some(slot) = rt.loo_slot {
                        self.loo_pcm[slot].habitat[idx] += sample;
                    }
                    if let Some(slot) = rt.source_pcm_slot {
                        sources[slot].habitat[idx] += sample;
                    }
                }
            }
            self.buf_presentation[idx] = acc_presentation;
            self.buf_habitat[idx] = acc_habitat;
            rhythms.advance_in_place(dt);
        }
    }

    pub fn is_idle(&self) -> bool {
        self.tones.is_empty()
    }

    // Finished tones are normally reclaimed at the start of the following hop.
    pub(crate) fn is_idle_at(&self, end: Tick) -> bool {
        self.tones.values().all(|rt| rt.tone.is_done(end))
    }

    /// A tone of this Voice lineage is live in the renderer (finished tones are
    /// reclaimed at the start of the next hop).
    pub(crate) fn is_source_sounding(&self, source_id: u64, generation: u32) -> bool {
        self.tones
            .active
            .iter()
            .any(|(key, _)| key.source_id == source_id && key.generation == generation)
    }

    pub(crate) fn active_tone_count(&self) -> usize {
        self.tones.len()
    }

    pub fn shutdown_at(&mut self, tick: Tick) {
        self.cutoff_tick = Some(tick);
        self.tones
            .retain_and_recycle(|_, rt| rt.tone.onset() <= tick);
        for rt in self.tones.values_mut() {
            rt.tone.note_off(tick);
        }
    }

    fn apply_phonation_batches(&mut self, phonation_batches: &[PhonationBatch], now: Tick) {
        let default_hold_ticks = max_phonation_hold_ticks(self.time);
        for batch in phonation_batches {
            if let Some(amount) = batch.motion_update {
                for (key, rt) in &mut self.tones {
                    if key.source_id == batch.source_id && key.generation == batch.source_generation
                    {
                        rt.tone.update_motion(batch.motion_clock, amount);
                        if let Some(shape) = &mut rt.support_shape {
                            shape.motion = amount;
                        }
                    }
                }
            }
            for cmd in &batch.cmds {
                match *cmd {
                    ToneCmd::On { tone_id, kick } => {
                        let key = ToneKey {
                            source_id: batch.source_id,
                            tone_id,
                            generation: batch.source_generation,
                        };
                        let spec = batch.tones.iter().find(|t| t.tone_id == tone_id);
                        if self.tones.contains_key(&key) {
                            continue;
                        }
                        let Some(spec) = spec else {
                            continue;
                        };
                        if let Some(cutoff) = self.cutoff_tick
                            && spec.onset >= cutoff
                        {
                            continue;
                        }
                        let default_hold_ticks = self.prototype.hold_ticks(default_hold_ticks);
                        let hold_ticks = spec.hold_ticks.unwrap_or(default_hold_ticks);
                        let maybe_tone = match self.tones.take_recycled(&spec.body) {
                            Some((body_shape, mut tone)) => {
                                if tone.reset_for_reuse(
                                    self.time,
                                    spec.onset,
                                    hold_ticks,
                                    spec.freq_hz,
                                    spec.amp,
                                    &spec.body,
                                    Some(spec.render_modulator.clone()),
                                    spec.adsr,
                                ) {
                                    Some((body_shape, tone))
                                } else {
                                    self.tones.put_recycled(body_shape, tone);
                                    None
                                }
                            }
                            None => Tone::from_snapshot_ref(
                                self.time,
                                spec.onset,
                                hold_ticks,
                                spec.freq_hz,
                                spec.amp,
                                Some(&spec.body),
                                Some(spec.render_modulator.clone()),
                                spec.adsr,
                            )
                            .map(|tone| (spec.body.clone(), tone)),
                        };
                        if let Some((body_shape, mut tone)) = maybe_tone {
                            self.research.bind_phrase(
                                &mut tone,
                                spec,
                                batch.source_id,
                                batch.source_generation,
                            );
                            self.enable_prototype_tone(&mut tone);
                            let seed_source = self
                                .prototype
                                .seed_source(batch.source_id, batch.source_generation);
                            tone.seed_modal_phases(modal_phase_seed(
                                seed_source,
                                spec.onset,
                                tone_id,
                            ));
                            #[cfg(test)]
                            tone.set_render_cost_oracle(self.sample_major_oracle);
                            if spec.body.needs_onset_motion_clock() {
                                // Standalone batches without a Voice use the score's clock.
                                tone.set_motion_clock(batch.motion_clock.unwrap_or_else(|| {
                                    crate::life::sound::pitch_motion::MotionClock {
                                        birth: 0,
                                        seed: modal_phase_seed(
                                            batch.source_id,
                                            u64::from(batch.source_generation),
                                            0,
                                        ),
                                    }
                                }));
                            }
                            tone.set_smoothing_tau_sec(spec.smoothing_tau_sec);
                            tone.note_on(spec.onset);
                            tone.arm_onset_trigger(kick.strength.max(0.0));
                            debug!(
                                target: "phonation::tone_on",
                                source_id = batch.source_id,
                                tone_id,
                                onset = spec.onset,
                                freq_hz = spec.freq_hz,
                                amp = spec.amp
                            );
                            self.tones.insert(
                                key,
                                RoutedTone {
                                    support_shape: Some(body_shape),
                                    #[cfg(feature = "research")]
                                    harmonic_sounding: false,
                                    tone,
                                    source_pcm_slot: None,
                                    loo_slot: None,
                                    routing: batch.routing,
                                    site_id: batch.body_policy.map_or(0, |source| source.site_id),
                                    self_slot: self.self_sound.iter().position(|sound| {
                                        sound.as_ref().is_some_and(|sound| {
                                            sound.source_id == batch.source_id
                                                && sound.generation == batch.source_generation
                                        })
                                    }),
                                    body_slot: self
                                        .body_capture
                                        .slot(key.source_id, key.generation),
                                },
                            );
                        }
                    }
                    ToneCmd::Off { tone_id, off_tick } => {
                        let key = ToneKey {
                            source_id: batch.source_id,
                            tone_id,
                            generation: batch.source_generation,
                        };
                        if let Some(rt) = self.tones.get_mut(&key) {
                            let replacement = batch.tones.iter().any(|spec| {
                                spec.onset == off_tick
                                    && spec.tone_id != tone_id
                                    && batch.cmds.iter().any(|cmd| {
                                        matches!(cmd, ToneCmd::On { tone_id, .. } if *tone_id == spec.tone_id)
                                    })
                            });
                            if replacement {
                                rt.tone.release_for_replacement(off_tick);
                            } else {
                                rt.tone.note_off(off_tick);
                            }
                        }
                    }
                    ToneCmd::Update { .. } => {}
                }
            }
            for cmd in &batch.cmds {
                let ToneCmd::Update {
                    tone_id,
                    at_tick,
                    update,
                } = *cmd
                else {
                    continue;
                };
                let key = ToneKey {
                    source_id: batch.source_id,
                    tone_id,
                    generation: batch.source_generation,
                };
                let Some(rt) = self.tones.get_mut(&key) else {
                    continue;
                };
                let tick = at_tick.unwrap_or(now);
                if !rt.tone.schedule_update(tick, update) {
                    tracing::warn!(
                        source_id = batch.source_id,
                        tone_id,
                        "phase3 Update rejected: closed input or invalid control"
                    );
                }
            }
        }
    }
}

#[cfg(feature = "research")]
impl ScheduleRenderer {
    pub(crate) fn support_body(
        &self,
        id: u64,
        generation: u32,
        now: Tick,
        rhythms: &MeterState,
        shape: &crate::life::sound::BodySnapshot,
    ) -> crate::life::support_action::Body {
        use crate::life::support_action::Body;
        let mut result = Body::Silent;
        for (key, routed) in &self.tones {
            if key.source_id != id
                || key.generation != generation
                || !routed.routing.to_habitat
                || routed.tone.is_done(now)
            {
                continue;
            }
            if !matches!(result, Body::Silent)
                || !routed.tone.supports_self_model()
                || routed.support_shape.as_ref() != Some(shape)
            {
                return Body::Unknown;
            }
            let (frequency, amplitude, envelope) = routed.tone.prediction_parameters(None);
            result = Body::One {
                pitch: frequency.log2(),
                energy: crate::life::tone_energy::ToneEnergy {
                    amplitude,
                    envelope,
                    control: Some(routed.tone.prediction_control(now, rhythms)),
                    scheduled_release: None,
                    sine: routed.tone.prediction_sine(now),
                    bank: routed.tone.prediction_bank(now, rhythms),
                },
            };
        }
        result
    }

    pub(crate) fn with_expression(
        mut self,
        expression: Option<crate::scenario::expression::Expression>,
    ) -> Self {
        self.research.set_expression(expression, self.time.hop);
        self
    }

    pub(crate) fn retain_phrase_sources(&mut self, mut active: impl FnMut(u64, u32) -> bool) {
        let tones = &self.tones;
        self.research.phrase_sources.retain(|key, _| {
            active(key.0, key.1)
                || tones.iter().any(|(id, rt)| {
                    id.source_id == key.0
                        && id.generation == key.1
                        && rt.tone.phrase_state.phrase.is_some()
                })
        });
    }
}

fn max_phonation_hold_ticks(time: Timebase) -> Tick {
    let max_sec: f32 = 60.0;
    let ticks = time.sec_to_tick(max_sec as f64);
    ticks.max(1)
}

pub(crate) fn modal_phase_seed(a: u64, b: u64, c: u64) -> u64 {
    let mut x = a ^ b.rotate_left(21) ^ c.rotate_left(42) ^ 0x9E37_79B9_7F4A_7C15;
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "research")]
    mod research {
        use super::*;

        #[test]
        fn expression_modulates_existing_tails_before_every_pcm_branch() {
            use crate::scenario::expression::Expression;
            let time = Timebase {
                fs: 8000.0,
                hop: 64,
            };
            let expression = Expression {
                start: 0.016,
                end: 0.08,
                arch: 1.0,
                ritard: 0.0,
                position: (0, 0),
                from_profile: false,
            };
            for oracle in [false, true] {
                let mut actual = ScheduleRenderer::new(time).with_expression(Some(expression));
                actual.sample_major_oracle = oracle;
                let mut baseline = ScheduleRenderer::new(time);
                let mut source = [SourcePcm {
                    owner: crate::core::stream::loo::OwnerKey {
                        namespace: crate::life::owner::VOICE,
                        id: 2,
                        generation: 7,
                    },
                    request: crate::core::stream::loo::ObservationRequest {
                        hr: true,
                        ..Default::default()
                    },
                    site_id: 0,
                    habitat: vec![0.0; 64],
                }];
                actual.loo_pcm = vec![SourcePcm {
                    owner: crate::life::owner::voice(2, 7),
                    request: source[0].request,
                    site_id: 0,
                    habitat: vec![0.0; 64],
                }];
                let observer = AcousticTemporalExpectation::new(8000).unwrap();
                actual.self_sound.push(Some(Box::new(SelfSound {
                    site_id: 0,
                    source_id: 2,
                    generation: 7,
                    used: true,
                    body: vec![0.0; 64],
                    habitat: vec![0.0; 64],
                    history: OwnSoundHistory::new(&observer, 0),
                })));
                let mut batch = outcome_batch(BodyKind::Sine);
                batch.tones[0].hold_ticks = Some(800);
                let mut changed = false;
                for hop in 0..14 {
                    let now = hop * 64;
                    let commands = if hop == 0 {
                        std::slice::from_ref(&batch)
                    } else {
                        &[]
                    };
                    let expected = baseline
                        .render(commands, now, &MeterState::default())
                        .unwrap()
                        .habitat
                        .to_vec();
                    let frame = actual
                        .render_with_source_pcm(
                            commands,
                            now,
                            &MeterState::default(),
                            &mut source,
                            std::iter::empty(),
                            |_, _, _, _| {},
                        )
                        .unwrap();
                    let pcm = frame.habitat.to_vec();
                    assert_pcm_bits(frame.presentation, &pcm);
                    for i in 0..64 {
                        let want = expected[i] * expression.gain((now + i as u64) as f64 / 8000.0);
                        assert_eq!(pcm[i].to_bits(), want.to_bits());
                        changed |= pcm[i] != expected[i];
                    }
                    assert_pcm_bits(&source[0].habitat, &pcm);
                    assert_pcm_bits(&actual.loo_pcm[0].habitat, &pcm);
                    let own = actual.self_sound[0].as_ref().unwrap();
                    assert_pcm_bits(&own.body, &pcm);
                    assert_pcm_bits(&own.habitat, &pcm);
                }
                assert!(changed);
            }
        }

        #[test]
        fn phase3_retirement_uses_source_generation_sum_not_single_sample() {
            let time = Timebase {
                fs: 48_000.0,
                hop: 64,
            };
            let mut tone = Tone::from_parts(
                time,
                0,
                100,
                220.0,
                0.2,
                Some(outcome_batch(BodyKind::Modal).tones[0].body.clone()),
                None,
                None,
            )
            .unwrap();
            tone.enable_phase3();
            tone.arm_onset_trigger(1.0);
            let mut now = 0;
            loop {
                tone.render_tick(now, time.fs, 1.0 / time.fs, &MeterState::default());
                now += 1;
                if tone.residual_bound(now).is_some_and(|b| b <= 0.75e-6) {
                    break;
                }
                assert!(now < 96_000);
            }
            let bound = tone.residual_bound(now).unwrap();
            assert!(bound > 0.5e-6);
            let mut renderer = ScheduleRenderer::new(time).with_prototype(true);
            for tone_id in [1, 2] {
                renderer.tones.insert(
                    ToneKey {
                        source_id: 2,
                        tone_id,
                        generation: 7,
                    },
                    RoutedTone {
                        site_id: 0,
                        support_shape: None,
                        harmonic_sounding: false,
                        tone: tone.clone(),
                        routing: Routing::default(),
                        self_slot: None,
                        body_slot: Default::default(),
                        source_pcm_slot: None,
                        loo_slot: None,
                    },
                );
            }
            renderer.retire_closed_sources(now);
            assert!(renderer.tones.values().all(|rt| !rt.tone.is_done(now)));
            let key = ToneKey {
                source_id: 2,
                generation: 7,
                tone_id: 2,
            };
            let tone = renderer.tones.remove(&key).unwrap();
            renderer.tones.insert(
                ToneKey {
                    generation: 8,
                    ..key
                },
                tone,
            );
            renderer.retire_closed_sources(now);
            assert!(renderer.tones.values().all(|rt| rt.tone.is_done(now)));
        }

        #[test]
        fn phrase_boundary_renderer_receipts_reservation_and_fork() {
            use crate::life::phrase_boundary::{PhraseBoundary, PhraseTone};
            let time = Timebase {
                fs: 1000.,
                hop: 100,
            };
            for reject in [
                "none",
                "identity",
                "generation",
                "expired",
                "intervening",
                "pitch",
                "cancelled",
            ] {
                let mut renderer = ScheduleRenderer::new(time);
                let mut phrase = PhraseBoundary::new(2, 7, time.fs, 1., [12., 4., 4.]);
                let batches: Vec<_> = [0., 1., 2., 6., 7., 8.]
                    .into_iter()
                    .enumerate()
                    .map(|(i, n)| {
                        let mut batch = outcome_batch(BodyKind::Sine);
                        let tone = &mut batch.tones[0];
                        tone.tone_id = i as u64 + 1;
                        tone.onset = i as u64 * 100 + 3;
                        tone.freq_hz = 100. * 2_f32.powf(n / 12.);
                        tone.hold_ticks = Some(if i == 5 { 1000 } else { 90 });
                        tone.phrase = Some(PhraseTone { reservation: None });
                        batch.cmds[0] = ToneCmd::On {
                            tone_id: tone.tone_id,
                            kick: OnsetKick { strength: 1. },
                        };
                        batch
                    })
                    .collect();
                for now in (0..600).step_by(100) {
                    renderer
                        .render(
                            if now == 0 { &batches } else { &[] },
                            now,
                            &MeterState::default(),
                        )
                        .unwrap();
                    let mut previous = None;
                    for receipt in renderer.research.execution_log.phrase.drain(..) {
                        assert_eq!(receipt.record.available_at, now + 100);
                        assert!(receipt.record.sample >= now && receipt.record.sample < now + 100);
                        assert!(previous.is_none_or(|p| p <= receipt.record.sample));
                        previous = Some(receipt.record.sample);
                        phrase.observe(&receipt, now + 100);
                    }
                }
                let mut reservation = phrase
                    .opportunity(603)
                    .expect("boundary reaches a legal opportunity");
                assert_eq!(reservation.gain, 0.8);
                reservation.tone = 7;
                match reject {
                    "identity" => reservation.tone = 99,
                    "generation" => reservation.generation = 8,
                    "expired" => reservation.expires = 603,
                    _ => {}
                }
                let mut target = outcome_batch(BodyKind::Sine);
                target.tones[0].tone_id = 7;
                target.tones[0].onset = 603;
                target.tones[0].phrase = Some(PhraseTone {
                    reservation: Some(reservation),
                });
                target.cmds[0] = ToneCmd::On {
                    tone_id: 7,
                    kick: OnsetKick { strength: 1. },
                };
                if reject == "cancelled" {
                    target.cmds.clear();
                }
                target.cmds.push(ToneCmd::Off {
                    tone_id: 6,
                    off_tick: 603,
                });
                let mut next = vec![target];
                if reject == "intervening" {
                    let mut early = next[0].clone();
                    early.tones[0].tone_id = 8;
                    early.tones[0].onset = 601;
                    early.tones[0].phrase = Some(PhraseTone { reservation: None });
                    early.cmds[0] = ToneCmd::On {
                        tone_id: 8,
                        kick: OnsetKick { strength: 1. },
                    };
                    next.push(early);
                }
                if reject == "pitch" {
                    // A still-held confirming tone loses support before the target On.
                    let rt = renderer
                        .tones
                        .get_mut(&ToneKey {
                            source_id: 2,
                            tone_id: 6,
                            generation: 7,
                        })
                        .unwrap();
                    rt.tone.schedule_update(
                        601,
                        ToneUpdate {
                            target_freq_hz: Some(120.),
                            ..Default::default()
                        },
                    );
                }
                renderer.render(&next, 600, &MeterState::default()).unwrap();
                let on = renderer
                    .research
                    .execution_log
                    .phrase
                    .iter()
                    .find(|r| r.record.kind == ExecutionKind::On && r.record.tone_id == 7);
                if reject == "cancelled" {
                    assert!(on.is_none());
                } else {
                    assert_eq!(on.unwrap().reaction_applied, reject == "none", "{reject}");
                    assert_eq!(
                        on.unwrap().gain,
                        if reject == "none" { 0.8 } else { 1. },
                        "{reject}"
                    );
                }
                let mut fork = renderer.fork_source(2);
                let expected = renderer
                    .render(&[], 700, &MeterState::default())
                    .unwrap()
                    .habitat
                    .to_vec();
                assert_eq!(
                    fork.render(&[], 700, &MeterState::default())
                        .unwrap()
                        .habitat,
                    expected
                );
            }
        }

        #[test]
        fn phrase_boundary_off_is_unique_and_precedes_same_sample_on() {
            use crate::life::phrase_boundary::PhraseTone;
            let mut renderer = ScheduleRenderer::new(Timebase {
                fs: 1000.,
                hop: 100,
            });
            let mut a = outcome_batch(BodyKind::Sine);
            a.tones[0].phrase = Some(PhraseTone { reservation: None });
            a.tones[0].hold_ticks = Some(1000);
            renderer
                .render(&[a.clone()], 0, &MeterState::default())
                .unwrap();
            renderer.research.execution_log.phrase.clear();
            a.cmds = vec![
                ToneCmd::Off {
                    tone_id: 1,
                    off_tick: 113,
                },
                ToneCmd::Off {
                    tone_id: 1,
                    off_tick: 113,
                },
                ToneCmd::On {
                    tone_id: 2,
                    kick: OnsetKick { strength: 1. },
                },
            ];
            a.tones[0].tone_id = 2;
            a.tones[0].onset = 113;
            renderer.render(&[a], 100, &MeterState::default()).unwrap();
            let receipts = &renderer.research.execution_log.phrase;
            assert_eq!(receipts.len(), 2);
            assert_eq!(receipts[0].record.kind, ExecutionKind::Off);
            assert_eq!(receipts[1].record.kind, ExecutionKind::On);
            assert_eq!(receipts[0].record.sample, receipts[1].record.sample);
            renderer.research.execution_log.phrase.clear();
            renderer
                .render(
                    &[PhonationBatch {
                        source_id: 2,
                        source_generation: 7,
                        cmds: vec![ToneCmd::Off {
                            tone_id: 1,
                            off_tick: 201,
                        }],
                        ..Default::default()
                    }],
                    200,
                    &MeterState::default(),
                )
                .unwrap();
            assert!(renderer.research.execution_log.phrase.is_empty());
        }

        #[test]
        fn phrase_boundary_overlap_remains_unsupported_after_the_latest_tone_releases() {
            use crate::life::phrase_boundary::PhraseTone;
            let mut renderer = ScheduleRenderer::new(Timebase {
                fs: 1000.,
                hop: 100,
            });
            let mut first = outcome_batch(BodyKind::Sine);
            first.tones[0].onset = 10;
            first.tones[0].hold_ticks = Some(1000);
            first.tones[0].phrase = Some(PhraseTone { reservation: None });
            let mut second = first.clone();
            second.tones[0].tone_id = 2;
            second.tones[0].hold_ticks = Some(10);
            second.cmds[0] = ToneCmd::On {
                tone_id: 2,
                kick: OnsetKick { strength: 1. },
            };
            renderer
                .render(&[first, second.clone()], 0, &MeterState::default())
                .unwrap();
            assert!(
                renderer
                    .research
                    .execution_log
                    .phrase
                    .iter()
                    .any(|r| r.record.kind == ExecutionKind::Missing)
            );
            let mut observer =
                crate::life::phrase_boundary::PhraseBoundary::new(2, 7, 1000., 1., [12., 4., 4.]);
            observer.trace_enabled = true;
            for receipt in &renderer.research.execution_log.phrase {
                if receipt.record.kind == ExecutionKind::On {
                    assert!(receipt.record.frequency_hz.is_some());
                    assert!(!receipt.interval_supported);
                }
                observer.observe(receipt, 100);
            }
            assert!(observer.trace.is_empty());
            assert!(observer.opportunity(100).is_none());
            renderer.research.execution_log.phrase.clear();
            second.tones[0].tone_id = 3;
            second.tones[0].onset = 110;
            second.cmds[0] = ToneCmd::On {
                tone_id: 3,
                kick: OnsetKick { strength: 1. },
            };
            renderer
                .render(&[second], 100, &MeterState::default())
                .unwrap();
            assert!(
                renderer
                    .research
                    .execution_log
                    .phrase
                    .iter()
                    .any(|r| r.record.kind == ExecutionKind::Missing && r.record.sample == 110)
            );
            assert!(
                renderer
                    .research
                    .execution_log
                    .phrase
                    .iter()
                    .filter(|r| r.record.kind == ExecutionKind::On)
                    .all(|r| !r.interval_supported)
            );
        }

        #[test]
        fn harmonic_renderer_keeps_pitch_updates_as_trajectory_and_records_late_offset() {
            use crate::temporal_cognition::harmonic_relations::{
                OFFSET, ONSET, OPPORTUNITY, runtime::Recorder,
            };
            for sample_major in [false, true] {
                let (recorder, records) = Recorder::channel();
                let mut renderer = ScheduleRenderer::new(Timebase {
                    fs: 1000.,
                    hop: 100,
                });
                renderer.sample_major_oracle = sample_major;
                renderer.research.harmonic_recorder = Some(recorder);
                let mut batch = outcome_batch(BodyKind::Sine);
                batch.tones[0].onset = 0;
                batch.tones[0].hold_ticks = Some(100);
                batch.tones[0].adsr = Some(crate::life::sound::ToneAdsr {
                    attack_sec: 0.,
                    decay_sec: 0.,
                    sustain_level: 1.,
                    release_sec: 0.,
                });
                batch.cmds.push(ToneCmd::Update {
                    tone_id: 1,
                    at_tick: Some(37),
                    update: ToneUpdate {
                        target_freq_hz: Some(440.),
                        ..Default::default()
                    },
                });
                renderer
                    .render(&[batch], 0, &MeterState::default())
                    .unwrap();
                let first: Vec<_> = records.try_iter().collect();
                assert_eq!(first.iter().filter(|r| r.flags & ONSET != 0).count(), 1);
                assert!(first.iter().all(|r| r.flags & OPPORTUNITY == 0));
                let trajectory = first
                    .iter()
                    .find(|r| r.sample == 100)
                    .unwrap()
                    .trajectory
                    .unwrap();
                assert_eq!(trajectory.pitch.value, f64::from(440f32.log2()));
                assert!(trajectory.sounding);
                // Ingestion follows cleanup: this late Off is executed during this hop,
                // and its finished tone is removed by the following hop's cleanup.
                let mut off = outcome_batch(BodyKind::Sine);
                off.tones.clear();
                off.cmds = vec![ToneCmd::Off {
                    tone_id: 1,
                    off_tick: 99,
                }];
                renderer
                    .render(&[off], 100, &MeterState::default())
                    .unwrap();
                let closing: Vec<_> = records.try_iter().collect();
                assert_eq!(closing.len(), 1);
                assert_eq!((closing[0].sample, closing[0].flags), (100, OFFSET));
                assert!(!closing[0].trajectory.unwrap().sounding);
                assert!(!renderer.is_idle());
                renderer.render(&[], 200, &MeterState::default()).unwrap();
                assert!(renderer.is_idle());
                assert!(records.try_iter().next().is_none());
            }
        }

        #[test]
        fn phrase_boundary_zero_tail_off_survives_hop_cleanup() {
            use crate::life::phrase_boundary::PhraseTone;
            let mut renderer = ScheduleRenderer::new(Timebase {
                fs: 1000.,
                hop: 100,
            });
            let mut batch = outcome_batch(BodyKind::Sine);
            batch.tones[0].onset = 0;
            batch.tones[0].hold_ticks = Some(100);
            batch.tones[0].phrase = Some(PhraseTone { reservation: None });
            batch.tones[0].adsr = Some(crate::life::sound::ToneAdsr {
                attack_sec: 0.,
                decay_sec: 0.,
                sustain_level: 1.,
                release_sec: 0.,
            });
            renderer
                .render(&[batch], 0, &MeterState::default())
                .unwrap();
            assert_eq!(renderer.research.execution_log.phrase.len(), 1);
            assert_eq!(
                renderer.research.execution_log.phrase[0].record.kind,
                ExecutionKind::On
            );
            renderer.research.execution_log.phrase.clear();
            renderer.render(&[], 100, &MeterState::default()).unwrap();
            assert_eq!(renderer.research.execution_log.phrase.len(), 1);
            let off = &renderer.research.execution_log.phrase[0].record;
            assert_eq!(off.kind, ExecutionKind::Off);
            assert_eq!((off.sample, off.available_at), (100, 200));
            renderer.research.execution_log.phrase.clear();
            renderer.render(&[], 200, &MeterState::default()).unwrap();
            assert!(renderer.research.execution_log.phrase.is_empty());
        }

        #[test]
        fn support_action_native_silence_is_not_new_onset_support() {
            use crate::life::support_action::{Action, Body, tests::fixture};
            let tb = Timebase { fs: 8000., hop: 64 };
            let rhythms = MeterState::default();
            let mut renderer = ScheduleRenderer::new(tb).with_prototype(true);
            let batch = outcome_batch(BodyKind::Modal);
            let shape = batch.tones[0].body.clone();
            assert!(matches!(
                renderer.support_body(2, 7, 0, &rhythms, &shape),
                Body::Silent
            ));
            let mut preview = Tone::from_parts(
                tb,
                13,
                80,
                337.,
                0.2,
                Some(shape.clone()),
                Some(batch.tones[0].render_modulator.clone()),
                None,
            )
            .unwrap();
            let mut context = fixture();
            context.onset = preview.preview_new_energy(
                tb,
                13,
                80,
                0.2,
                shape.amp_scale,
                None,
                batch.tones[0].render_modulator.clone(),
                &rhythms,
                true,
            );
            assert!(context.onset.is_none());
            context.body = renderer.support_body(2, 7, 0, &rhythms, &shape);
            assert_eq!(context.choose(512, 1024, Action::Onset), Action::Onset);
            renderer.render(&[batch], 0, &rhythms).unwrap();
            context.body = renderer.support_body(2, 7, 64, &rhythms, &shape);
            assert!(matches!(context.body, Body::Unknown));
            assert_eq!(
                context.choose(512, 1024, Action::Continue),
                Action::Continue
            );
        }

        #[cfg(feature = "profile-alloc")]
        #[test]
        fn tone_pool_steady_state_onsets_do_not_allocate() {
            let time = Timebase {
                fs: 48_000.0,
                hop: 256,
            };
            let rhythms = MeterState::default();
            for kind in [BodyKind::Sine, BodyKind::Harmonic, BodyKind::Modal] {
                let mut renderer = ScheduleRenderer::new(time);
                let mut batch = outcome_batch(kind);
                batch.tones[0].hold_ticks = Some(64);
                batch.tones[0].phrase =
                    Some(crate::life::phrase_boundary::PhraseTone { reservation: None });
                batch.tones[0].adsr = Some(crate::life::sound::ToneAdsr {
                    attack_sec: 0.001,
                    decay_sec: 0.001,
                    sustain_level: 1.0,
                    release_sec: 0.001,
                });
                // Warm up 2 slots (overlapping release + recycled tone) before measuring.
                for cycle in 0..4u64 {
                    let now = cycle * 512;
                    let id = cycle + 1;
                    batch.tones[0].tone_id = id;
                    batch.tones[0].onset = now;
                    if let ToneCmd::On { tone_id, .. } = &mut batch.cmds[0] {
                        *tone_id = id;
                    }
                    renderer
                        .render(std::slice::from_ref(&batch), now, &rhythms)
                        .unwrap();
                    assert_eq!(renderer.research.execution_log.phrase.len(), 2);
                    renderer.render(&[], now + 256, &rhythms).unwrap();
                }
                crate::runtime_profile::begin_allocations();
                for cycle in 4..24u64 {
                    let now = cycle * 512;
                    let id = cycle + 1;
                    batch.tones[0].tone_id = id;
                    batch.tones[0].onset = now;
                    if let ToneCmd::On { tone_id, .. } = &mut batch.cmds[0] {
                        *tone_id = id;
                    }
                    renderer
                        .render(std::slice::from_ref(&batch), now, &rhythms)
                        .unwrap();
                    assert_eq!(renderer.research.execution_log.phrase.len(), 2);
                    renderer.render(&[], now + 256, &rhythms).unwrap();
                }
                let counts = crate::runtime_profile::finish_allocations().unwrap();
                assert_eq!(
                    (counts.count, counts.bytes),
                    (0, 0),
                    "steady-state tone reuse must not allocate for {kind:?}"
                );
            }
        }
    }

    use super::*;
    use crate::config::RoomMode;
    use crate::core::room::york_response;

    impl ScheduleRenderer {
        pub(crate) fn with_prototype(mut self, prototype: bool) -> Self {
            self.prototype = RenderPrototype::from_enabled(prototype);
            self
        }

        #[cfg(all(feature = "native", feature = "loo-diagnostic", feature = "research"))]
        pub(crate) fn oracle_readers(
            &self,
            live: &std::collections::BTreeSet<(u64, u32)>,
            sources: &[SourcePcm],
            now: Tick,
        ) -> [usize; 6] {
            use std::collections::BTreeSet;
            let retiring = crate::runtime::room_performance::oracle::retiring(live, now);
            let dorsal: BTreeSet<_> = self
                .self_sound
                .iter()
                .flatten()
                .map(|s| (s.source_id, s.generation))
                .collect();
            [
                live.len(),
                retiring,
                dorsal.len(),
                self.loo_pcm.len(),
                sources.len(),
                self.room.as_ref().unwrap().counts().active - 3,
            ]
        }

        pub(crate) fn habitat_output(&self) -> &[f32] {
            &self.buf_habitat
        }
    }

    use crate::life::phonation_engine::{OnsetKick, ToneUpdate};
    use crate::life::sound::{BodyKind, BodySnapshot, RenderModulatorSpec, default_release_ticks};
    use crate::life::voice::{PhonationBatch, ToneSpec};

    fn assert_pcm_bits(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(actual.to_bits(), expected.to_bits(), "sample {index}");
        }
    }

    #[test]
    fn room_buses_preserve_routes_and_their_tails_when_dry_inputs_rejoin() {
        let time = Timebase {
            fs: 48000.,
            hop: 512,
        };
        let rhythms = MeterState::default();
        assert!(
            RoomBuses::prepare(
                RoomMode::Off,
                crate::core::room::RoomKind::YorkMinster,
                time.hop,
                0,
                false
            )
            .unwrap()
            .is_none()
        );
        for mode in [RoomMode::Presentation, RoomMode::Both] {
            let mut ir = york_response();
            if mode == RoomMode::Presentation {
                for tap in &mut ir[1..] {
                    *tap *= 12. / 23.5;
                }
            }
            for habitat_first in [true, false] {
                let mut wet = ScheduleRenderer::new(time);
                wet.room = RoomBuses::prepare(
                    mode,
                    crate::core::room::RoomKind::YorkMinster,
                    time.hop,
                    0,
                    false,
                )
                .unwrap();
                assert_eq!(
                    wet.room.as_ref().unwrap().habitat.is_some(),
                    mode == RoomMode::Both
                );
                let mut dry = ScheduleRenderer::new(time);
                let mut history = [Vec::new(), Vec::new()];
                for hop in 0..4 {
                    let now = hop * time.hop as Tick;
                    let mut batch = outcome_batch(BodyKind::Sine);
                    batch.tones[0].onset += now;
                    batch.tones[0].adsr = Some(crate::life::sound::ToneAdsr {
                        attack_sec: 0.,
                        decay_sec: 0.,
                        sustain_level: 1.,
                        release_sec: 0.,
                    });
                    if hop == 0 {
                        batch.routing = Routing {
                            to_habitat: habitat_first,
                            to_presentation: !habitat_first,
                        };
                    }
                    let commands = if hop == 0 || hop == 2 {
                        std::slice::from_ref(&batch)
                    } else {
                        &[]
                    };
                    let x = dry.render(commands, now, &rhythms).unwrap();
                    let y = wet.render(commands, now, &rhythms).unwrap();
                    if hop == 2 {
                        assert_pcm_bits(x.habitat, x.presentation);
                        assert!(x.habitat.iter().any(|&v| v != 0.));
                        assert_ne!(y.habitat, y.presentation);
                    }
                    if hop < 2 {
                        let isolated = if habitat_first {
                            y.presentation
                        } else {
                            y.habitat
                        };
                        assert!(isolated.iter().all(|s| s.to_bits() == 0));
                    }
                    for (bus, (input, output)) in
                        [(x.habitat, y.habitat), (x.presentation, y.presentation)]
                            .into_iter()
                            .enumerate()
                    {
                        history[bus].extend_from_slice(input);
                        if mode == RoomMode::Presentation && bus == 0 {
                            assert_pcm_bits(output, input);
                            continue;
                        }
                        for (i, &sample) in output.iter().enumerate() {
                            let n = now as usize + i;
                            let expected: f64 = history[bus][..=n]
                                .iter()
                                .rev()
                                .zip(&ir)
                                .map(|(&x, &h)| f64::from(x) * f64::from(h))
                                .sum();
                            assert!(
                                (f64::from(sample) - expected).abs() < 1e-5,
                                "hop {hop}, bus {bus}, sample {i}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn tone_blocks_match_sample_major_pcm_controls_and_history_bits() {
        use crate::core::meter::MeterBand;
        let time = Timebase { fs: 8000., hop: 64 };
        let rhythms = MeterState {
            subdivision: MeterBand {
                phase: 2.9,
                freq_hz: 7.1,
                amplitude: 0.8,
                confidence: 0.7,
            },
            beat: MeterBand {
                phase: -2.5,
                freq_hz: 2.3,
                amplitude: 0.6,
                confidence: 0.9,
            },
            measure: MeterBand {
                phase: 0.4,
                freq_hz: 0.8,
                amplitude: 0.5,
                confidence: 0.6,
            },
            measure_ratio: 3,
            ..Default::default()
        };
        let match_bits =
            |id: u64,
             start: u64,
             window: usize,
             m: &crate::core::history_prediction::PredictionMatch<'_>| {
                let mut bits = vec![
                    id,
                    start,
                    window as u64,
                    m.issued_step,
                    m.target_step,
                    m.requested_frame.unwrap_or(u64::MAX),
                    m.completed_before_issue,
                ];
                for values in [
                    m.history_weight,
                    m.recurrence,
                    m.history,
                    m.mixed,
                    m.observed,
                ] {
                    bits.extend(values.map(|v| u64::from(v.to_bits())));
                }
                bits.extend(m.issued_features.unwrap_or(&[]).iter().map(|v| v.to_bits()));
                bits
            };
        for prototype in [
            false,
            #[cfg(feature = "research")]
            true,
        ] {
            for kind in [BodyKind::Sine, BodyKind::Harmonic, BodyKind::Modal] {
                let mut actual = ScheduleRenderer::new(time).with_prototype(prototype);
                let mut oracle = ScheduleRenderer::new(time).with_prototype(prototype);
                oracle.sample_major_oracle = true;
                let mut observer = AcousticTemporalExpectation::new(time.fs as u32).unwrap();
                let mut sources = [2, 2, 3, 9, 12, 999]
                    .into_iter()
                    .enumerate()
                    .map(|(index, id)| SourcePcm {
                        owner: crate::life::owner::voice(id, if index == 1 { 8 } else { 7 }),
                        request: crate::core::stream::loo::ObservationRequest {
                            hr: true,
                            ..Default::default()
                        },
                        site_id: 0,
                        habitat: vec![0.; time.hop],
                    })
                    .collect::<Vec<_>>();
                let mut expected_sources = sources
                    .iter()
                    .map(|s| SourcePcm {
                        owner: s.owner,
                        request: crate::core::stream::loo::ObservationRequest {
                            hr: true,
                            ..Default::default()
                        },
                        site_id: 0,
                        habitat: s.habitat.clone(),
                    })
                    .collect::<Vec<_>>();
                let mut batches = Vec::new();
                // Deliberately insert in a different order from ToneKey traversal.
                for (index, (source, tone, generation, routing)) in [
                    (
                        9,
                        7,
                        7,
                        Routing {
                            to_presentation: true,
                            to_habitat: false,
                        },
                    ),
                    (
                        2,
                        5,
                        7,
                        Routing {
                            to_presentation: false,
                            to_habitat: true,
                        },
                    ),
                    (3, 1, 7, Routing::default()),
                    (2, 3, 8, Routing::default()),
                    (2, 1, 7, Routing::default()),
                    (
                        2,
                        2,
                        7,
                        Routing {
                            to_presentation: false,
                            to_habitat: false,
                        },
                    ),
                ]
                .into_iter()
                .enumerate()
                {
                    let mut batch = outcome_batch(kind);
                    batch.source_id = source;
                    batch.source_generation = generation;
                    batch.routing = routing;
                    batch.cmds[0] = ToneCmd::On {
                        tone_id: tone,
                        kick: OnsetKick { strength: 0.7 },
                    };
                    let spec = &mut batch.tones[0];
                    spec.tone_id = tone;
                    spec.onset = [127, 63, 64, 17, 13, 0][index];
                    spec.hold_ticks = Some(2500);
                    #[cfg(feature = "research")]
                    if matches!(index, 1 | 4) {
                        spec.phrase =
                            Some(crate::life::phrase_boundary::PhraseTone { reservation: None });
                    }
                    spec.freq_hz += index as f32 * 59.3;
                    spec.amp = [0.2, 0.001, 0.7, 0.1, 0.003, 0.4][index];
                    spec.smoothing_tau_sec = 0.002;
                    spec.body.spread = 0.23;
                    spec.body.unison = 3;
                    spec.body.motion = 0.31;
                    spec.body.inharmonic = 0.12;
                    spec.render_modulator = match index % 3 {
                        0 => RenderModulatorSpec::DroneSway {
                            phase: 0.3,
                            sway_rate: 0.7,
                        },
                        _ => RenderModulatorSpec::Unmodulated,
                    };
                    batches.push(batch);
                }
                let mut matched_count = 0;
                let mut sounded = false;
                let mut retired_with_tail = false;
                for hop in 0..600 {
                    let now = hop * time.hop as Tick;
                    let ids = if hop < 8 { [2, 3, 9] } else { [2, 3, 12] };
                    actual.prepare_self_sound(ids.into_iter().map(|id| (id, 7, 0)), now, &observer);
                    oracle.prepare_self_sound(ids.into_iter().map(|id| (id, 7, 0)), now, &observer);
                    // This exact renderer control compares the same observer schedule.
                    // Independent observers deliberately stagger their factor refreshes.
                    for own in actual.self_sound.iter().flatten() {
                        let other = oracle
                            .self_sound
                            .iter_mut()
                            .flatten()
                            .find(|other| other.source_id == own.source_id)
                            .unwrap();
                        other
                            .history
                            .external
                            .align_refactor_phase(&own.history.external);
                    }
                    let mut commands = if hop == 0 {
                        batches.clone()
                    } else {
                        Vec::new()
                    };
                    if hop == 1 {
                        let mut controls = batches[4].clone();
                        controls.tones.clear();
                        controls.cmds = vec![
                            ToneCmd::Update {
                                tone_id: 1,
                                at_tick: Some(now + 31),
                                update: ToneUpdate {
                                    target_freq_hz: Some(521.),
                                    target_amp: Some(0.11),
                                    continuous_drive: Some(0.5),
                                },
                            },
                            ToneCmd::Update {
                                tone_id: 1,
                                at_tick: Some(now + 31),
                                update: ToneUpdate {
                                    target_freq_hz: Some(613.),
                                    ..Default::default()
                                },
                            },
                            ToneCmd::Update {
                                tone_id: 1,
                                at_tick: Some(now + 64),
                                update: ToneUpdate {
                                    target_amp: Some(0.04),
                                    ..Default::default()
                                },
                            },
                            ToneCmd::Off {
                                tone_id: 1,
                                off_tick: now + 57,
                            },
                        ];
                        commands.push(controls.clone());
                        controls.source_generation = 6;
                        controls.cmds = vec![ToneCmd::Update {
                            tone_id: 1,
                            at_tick: None,
                            update: ToneUpdate {
                                target_amp: Some(0.9),
                                ..Default::default()
                            },
                        }];
                        commands.push(controls);
                    }
                    if hop == 8 {
                        retired_with_tail = actual.tones.keys().any(|k| k.source_id == 9);
                        let mut newborn = batches[0].clone();
                        newborn.source_id = 12;
                        newborn.tones[0].onset = now + 23;
                        commands.push(newborn);
                    }
                    if hop == 40 {
                        actual.shutdown_at(now + 21);
                        oracle.shutdown_at(now + 21);
                    }
                    let mut matches = Vec::new();
                    let mut expected_matches = Vec::new();
                    let frame = actual
                        .render_with_source_pcm(
                            &commands,
                            now,
                            &rhythms,
                            &mut sources,
                            std::iter::empty(),
                            |id, start, window, m| matches.push(match_bits(id, start, window, m)),
                        )
                        .unwrap();
                    let expected = oracle
                        .render_with_source_pcm(
                            &commands,
                            now,
                            &rhythms,
                            &mut expected_sources,
                            std::iter::empty(),
                            |id, start, window, m| {
                                expected_matches.push(match_bits(id, start, window, m))
                            },
                        )
                        .unwrap();
                    assert_pcm_bits(frame.presentation, expected.presentation);
                    assert_pcm_bits(frame.habitat, expected.habitat);
                    sounded |= frame.habitat.iter().any(|v| *v != 0.);
                    observer.process(now, frame.habitat, |_| {});
                    assert_eq!(matches, expected_matches);
                    matched_count += matches.len();
                    for (source, expected) in sources.iter().zip(&expected_sources) {
                        assert_pcm_bits(&source.habitat, &expected.habitat);
                    }
                    assert_eq!(
                        actual.tones.keys().collect::<Vec<_>>(),
                        oracle.tones.keys().collect::<Vec<_>>()
                    );
                    for (key, actual_tone) in &actual.tones {
                        actual_tone
                            .tone
                            .assert_render_state_bits(&oracle.tones[key].tone);
                    }
                    for id in ids {
                        let own = actual
                            .self_sound
                            .iter_mut()
                            .flatten()
                            .find(|s| s.source_id == id)
                            .unwrap();
                        let other = oracle
                            .self_sound
                            .iter_mut()
                            .flatten()
                            .find(|s| s.source_id == id)
                            .unwrap();
                        assert_pcm_bits(&own.body, &other.body);
                        assert_pcm_bits(&own.habitat, &other.habitat);
                        assert_pcm_bits(&own.history.profile, &other.history.profile);
                        let through = own.history.observed_through_frame();
                        assert_eq!(through, other.history.observed_through_frame());
                        if let Some(start) = through.checked_sub(80) {
                            assert_eq!(
                                own.history
                                    .observed_external_energy(start, through)
                                    .map(|a| a.map(f32::to_bits)),
                                other
                                    .history
                                    .observed_external_energy(start, through)
                                    .map(|a| a.map(f32::to_bits))
                            );
                        }
                        if let Some(mut forecast) = observer.forecast() {
                            let mut expected = forecast;
                            observer.use_external_energy(&mut forecast, &mut own.history.external);
                            observer
                                .use_external_energy(&mut expected, &mut other.history.external);
                            for ahead in [0, 80, 800, 8000, 32000] {
                                assert_eq!(
                                    forecast
                                        .band_energy_at((now + ahead) as f64)
                                        .map(|a| a.map(f32::to_bits)),
                                    expected
                                        .band_energy_at((now + ahead) as f64)
                                        .map(|a| a.map(f32::to_bits))
                                );
                            }
                        }
                        let errors = own.history.take_prediction_errors();
                        let expected = other.history.take_prediction_errors();
                        let error_bits = |errors: Option<(
                            u64,
                            u64,
                            usize,
                            crate::core::history_prediction::PredictionErrorTotals,
                        )>| {
                            errors.map(|(from, through, window, e)| {
                                let mut bits = vec![from, through, window as u64, e.issued];
                                bits.extend(e.completed);
                                for matrix in [
                                    e.recurrence_squared_error,
                                    e.history_squared_error,
                                    e.mixed_squared_error,
                                ] {
                                    bits.extend(matrix.into_iter().flatten().map(f64::to_bits));
                                }
                                bits
                            })
                        };
                        assert_eq!(error_bits(errors), error_bits(expected));
                    }
                    #[cfg(feature = "research")]
                    if !actual.research.execution_log.phrase.is_empty()
                        || !oracle.research.execution_log.phrase.is_empty()
                    {
                        assert_eq!(
                            serde_json::to_value(&actual.research.execution_log.phrase).unwrap(),
                            serde_json::to_value(&oracle.research.execution_log.phrase).unwrap(),
                            "phrase receipts at hop {hop}",
                        );
                        actual.research.execution_log.phrase.clear();
                        oracle.research.execution_log.phrase.clear();
                    }
                }
                assert!(sounded && retired_with_tail && matched_count > 0);
                assert!(actual.is_idle() && oracle.is_idle(), "{prototype} {kind:?}");
                println!(
                    "BLOCK_ORACLE prototype={prototype} body={kind:?} hops=600 matches={matched_count}"
                );
            }
        }
    }

    #[cfg(feature = "profile-alloc")]
    #[test]
    fn legacy_and_phase3_hops_add_no_allocations_after_on_handoff() {
        let time = Timebase {
            fs: 48_000.0,
            hop: 64,
        };
        for prototype in [
            false,
            #[cfg(feature = "research")]
            true,
        ] {
            for kind in [BodyKind::Sine, BodyKind::Harmonic, BodyKind::Modal] {
                let mut renderer = ScheduleRenderer::new(time).with_prototype(prototype);
                let mut batch = outcome_batch(kind);
                batch.tones[0].onset = 0;
                batch.tones[0].hold_ticks = Some(512);
                batch.tones[0].render_modulator = RenderModulatorSpec::Unmodulated;
                renderer
                    .render(std::slice::from_ref(&batch), 0, &MeterState::default())
                    .unwrap();
                crate::runtime_profile::begin_allocations();
                for now in (64..96_000).step_by(64) {
                    let frame = renderer.render(&[], now, &MeterState::default()).unwrap();
                    std::hint::black_box(frame);
                }
                let count = crate::runtime_profile::finish_allocations().unwrap();
                assert_eq!((count.count, count.bytes), (0, 0), "{prototype} {kind:?}");
                assert!(renderer.is_idle());
                println!(
                    "RENDER_ALLOCATION prototype={prototype} body={kind:?} count={} bytes={}",
                    count.count, count.bytes
                );
            }
        }
    }

    #[test]
    fn restrike_and_release_follow_the_generation_clock_through_rebirth() {
        use crate::life::voice::VoiceMetadata;
        use crate::scenario::{
            VoiceSpec,
            control::{BodyMethod, VoiceControl},
        };
        let time = Timebase {
            fs: 48000.,
            hop: 64,
        };
        let rhythms = MeterState::default();
        let mut control = VoiceControl::default();
        control.body.method = BodyMethod::Harmonic;
        control.body.timbre.motion = 20.0;
        let spec = VoiceSpec {
            control,
            lifecycle: Default::default(),
        };
        let new_voice = |generation, birth| {
            let mut voice = spec.spawn(
                2,
                0,
                VoiceMetadata {
                    generation,
                    ..Default::default()
                },
                time.fs,
                71,
            );
            voice.birth_tick = Some(birth);
            voice
        };
        let make_batch = |voice: &mut crate::life::voice::Voice, onset, tone_id| {
            let mut batch = voice.tick_phonation(&time, onset, &rhythms, 1.);
            let mut note = outcome_batch(BodyKind::Harmonic).tones.remove(0);
            note.body = voice.body_snapshot();
            note.body.ratios = Some(vec![1.].into());
            note.tone_id = tone_id;
            note.onset = onset;
            note.hold_ticks = Some(8192);
            batch.tones = vec![note];
            batch.cmds = vec![ToneCmd::On {
                tone_id,
                kick: OnsetKick { strength: 1. },
            }];
            batch
        };
        let mut parent = new_voice(7, 13);
        let first = make_batch(&mut parent, 35, 1);
        let clock = first.motion_clock.unwrap();
        let mut renderer = ScheduleRenderer::new(time);
        renderer.apply_phonation_batches(&[first], 35);
        let mut next = make_batch(&mut parent, 941, 2);
        assert_eq!(next.motion_clock, Some(clock));
        next.cmds.push(ToneCmd::Off {
            tone_id: 1,
            off_tick: 941,
        });
        let reborn = make_batch(&mut new_voice(8, 941), 941, 1);
        let young = reborn.motion_clock.unwrap();
        assert_ne!(clock.seed, young.seed);
        assert_eq!(young.birth, 941);
        for tick in 35..941 {
            let tone = &mut renderer.tones.values_mut().next().unwrap().tone;
            tone.render_tick(tick, time.fs, 1. / time.fs, &rhythms);
        }
        renderer.apply_phonation_batches(&[next, reborn], 941);
        assert_eq!(renderer.tones.len(), 3);
        for tick in 941..966 {
            for (key, rt) in &mut renderer.tones {
                let clock = if key.generation == 7 { clock } else { young };
                let before = rt.tone.prediction_bank(tick, &rhythms).unwrap().lanes[0].state;
                rt.tone.render_tick(tick, time.fs, 1. / time.fs, &rhythms);
                let after = rt.tone.prediction_bank(tick + 1, &rhythms).unwrap().lanes[0].state;
                let angle = (before[0] * after[1] - before[1] * after[0])
                    .atan2(before[0] * after[0] + before[1] * after[1]);
                let hz = angle * time.fs / std::f32::consts::TAU;
                assert!(
                    (hz - 337. * (1. + clock.offset(tick, time.fs, 20.0))).abs() < 0.01,
                    "{key:?} tick={tick} Hz={hz}"
                );
            }
        }
        // A live amount change also reaches the releasing tone, and leaves the
        // overlapping younger generation on its own trajectory.
        for (tick, amount) in [(966, 0.), (967, 5.0)] {
            parent
                .apply_update(&crate::scenario::control::ControlUpdate {
                    timbre_motion: Some(amount),
                    ..Default::default()
                })
                .unwrap();
            let mut patch = parent.tick_phonation(&time, tick, &rhythms, 1.);
            assert_eq!(patch.motion_update, Some(amount));
            patch.cmds.clear();
            let before: Vec<_> = renderer
                .tones
                .values()
                .map(|rt| rt.tone.prediction_bank(tick, &rhythms).unwrap().lanes[0].state)
                .collect();
            renderer.apply_phonation_batches(&[patch], tick);
            for ((key, rt), [x, y]) in renderer.tones.iter_mut().zip(before) {
                rt.tone.render_tick(tick, time.fs, 1. / time.fs, &rhythms);
                let [xx, yy] = rt.tone.prediction_bank(tick + 1, &rhythms).unwrap().lanes[0].state;
                let hz = (x * yy - y * xx).atan2(x * xx + y * yy) * time.fs / std::f32::consts::TAU;
                let (clock, amount) = if key.generation == 7 {
                    (clock, amount)
                } else {
                    (young, 20.0)
                };
                assert!((hz - 337. * (1. + clock.offset(tick, time.fs, amount))).abs() < 0.01);
            }
        }
    }

    #[test]
    fn full_tone_pool_can_reuse_a_new_timbre() {
        let mut renderer = ScheduleRenderer::new(Timebase {
            fs: 48000.,
            hop: 256,
        });
        let mut batch = outcome_batch(BodyKind::Harmonic);
        for i in 0..=TONE_POOL_RECYCLE_CAP {
            batch.tones[0].body.brightness = i as f32 / TONE_POOL_RECYCLE_CAP as f32;
            renderer.apply_phonation_batches(std::slice::from_ref(&batch), 0);
            renderer.tones.retain_and_recycle(|_, _| false);
        }
        assert_eq!(renderer.tones.free.len(), TONE_POOL_RECYCLE_CAP);
        assert!(renderer.tones.take_recycled(&batch.tones[0].body).is_some());
    }

    pub(super) fn outcome_batch(kind: BodyKind) -> PhonationBatch {
        PhonationBatch {
            motion_clock: None,
            motion_update: None,
            body_policy: None,
            source_id: 2,
            source_generation: 7,
            routing: Routing::default(),
            cmds: vec![ToneCmd::On {
                tone_id: 1,
                kick: OnsetKick { strength: 1. },
            }],
            tones: vec![ToneSpec {
                #[cfg(feature = "research")]
                phrase: None,
                participation_onset: false,
                tone_id: 1,
                onset: 13,
                hold_ticks: Some(80),
                freq_hz: 337.,
                amp: 0.2,
                smoothing_tau_sec: 0.,
                body: BodySnapshot {
                    kind,
                    attack_noise: 0.,
                    amp_scale: 1.,
                    brightness: 0.4,
                    inharmonic: 0.,
                    spread: 0.,
                    unison: 1,
                    motion: 0.,
                    ratios: None,
                },
                render_modulator: RenderModulatorSpec::Unmodulated,
                adsr: None,
            }],
            onsets: Vec::new(),
        }
    }

    /// The control keeps observation and learning but strips the policy facts and

    #[test]
    fn flora_enters_external_history_without_entering_voice_body_or_own_habitat() {
        use crate::core::landscape::Landscape;
        use crate::core::log2space::Log2Space;
        use crate::life::flora::Flora;
        use crate::scenario::{FloraSeeding, FloraSpec, FloraTone};
        for prototype in [
            false,
            #[cfg(feature = "research")]
            true,
        ] {
            for oracle in [false, true] {
                let time = Timebase {
                    fs: 8000.0,
                    hop: 80,
                };
                let observer = AcousticTemporalExpectation::new(time.fs as u32).unwrap();
                let mut expected_history = OwnSoundHistory::new(&observer, 0);
                let mut tracked = ScheduleRenderer::new(time).with_prototype(prototype);
                tracked.sample_major_oracle = oracle;
                let mut voice_only = ScheduleRenderer::new(time).with_prototype(prototype);
                voice_only.sample_major_oracle = oracle;
                tracked.prepare_self_sound(std::iter::once((2, 7, 0)), 0, &observer);
                let landscape = Landscape::new(Log2Space::new(110.0, 1760.0, 48));
                let mut flora = [Flora::new(
                    7,
                    FloraSpec {
                        pace: 1.0,
                        leave_self_out: true,
                        amp: 0.2,
                        fade_sec: 0.0,
                        tone: FloraTone::Sine,
                        residual: true,
                        routing: Routing {
                            to_presentation: false,
                            to_habitat: true,
                        },
                        ..Default::default()
                    },
                    (220.0, 880.0),
                    FloraSeeding::Uniform,
                    42,
                    &landscape,
                    time.fs,
                    time.hop,
                )];
                let mut batch = outcome_batch(BodyKind::Sine);
                batch.tones[0].onset = 0;
                batch.tones[0].hold_ticks = Some(8000);
                batch.tones[0].render_modulator = RenderModulatorSpec::Unmodulated;
                let rhythms = MeterState::default();
                let mut sources = [SourcePcm {
                    owner: crate::core::stream::loo::OwnerKey {
                        namespace: crate::life::owner::VOICE,
                        id: 2,
                        generation: 7,
                    },
                    request: crate::core::stream::loo::ObservationRequest {
                        hr: true,
                        ..Default::default()
                    },
                    site_id: 0,
                    habitat: vec![0.; time.hop],
                }];
                for hop in 0..20 {
                    let now = hop * time.hop as u64;
                    let batches = if hop == 0 {
                        std::slice::from_ref(&batch)
                    } else {
                        &[]
                    };
                    flora[0].advance(&landscape);
                    let actual = tracked
                        .render_with_source_pcm(
                            batches,
                            now,
                            &rhythms,
                            &mut sources,
                            flora
                                .iter_mut()
                                .map(|f| f as &mut dyn crate::life::placed::PlacedSource),
                            |_, _, _, _| {},
                        )
                        .unwrap();
                    let control = voice_only.render(batches, now, &rhythms).unwrap();
                    assert_eq!(actual.presentation, control.presentation);
                    assert_ne!(actual.habitat, control.habitat);
                    expected_history.process(
                        now,
                        control.presentation,
                        control.habitat,
                        actual.habitat,
                        |_, _, _| {},
                    );
                    let own = tracked
                        .self_sound
                        .iter()
                        .flatten()
                        .find(|s| s.source_id == 2)
                        .unwrap();
                    assert_eq!(own.body, control.presentation);
                    assert_eq!(own.habitat, control.habitat);
                    assert_eq!(sources[0].habitat, control.habitat);
                    let end = now + time.hop as u64;
                    let expected = expected_history.observed_external_energy(now, end).unwrap();
                    assert!(expected.iter().sum::<f32>() > 0.0);
                    assert_eq!(
                        own.history.observed_external_energy(now, end),
                        Some(expected)
                    );
                }
            }
        }
    }

    #[test]
    fn source_pcm_preserves_mix_and_separates_routing_and_generation() {
        let time = Timebase { fs: 8000., hop: 64 };
        let rhythms = MeterState::default();
        for kind in [BodyKind::Sine, BodyKind::Harmonic, BodyKind::Modal] {
            let own = outcome_batch(kind);
            let mut other = own.clone();
            other.source_id = 3;
            other.tones[0].freq_hz = 466.;
            let mut decor = own.clone();
            decor.tones[0].tone_id = 2;
            decor.cmds[0] = ToneCmd::On {
                tone_id: 2,
                kick: OnsetKick { strength: 1. },
            };
            decor.routing.to_habitat = false;
            let batches = [own.clone(), other, decor];
            let mut captured = ScheduleRenderer::new(time);
            let mut ordinary = ScheduleRenderer::new(time);
            let mut own_reference = ScheduleRenderer::new(time);
            let mut scratch = [
                SourcePcm {
                    owner: crate::core::stream::loo::OwnerKey {
                        namespace: crate::life::owner::VOICE,
                        id: 2,
                        generation: 7,
                    },
                    request: crate::core::stream::loo::ObservationRequest {
                        hr: true,
                        ..Default::default()
                    },
                    site_id: 0,
                    habitat: vec![0.; time.hop],
                },
                SourcePcm {
                    owner: crate::core::stream::loo::OwnerKey {
                        namespace: crate::life::owner::VOICE,
                        id: 2,
                        generation: 8,
                    },
                    request: crate::core::stream::loo::ObservationRequest {
                        hr: true,
                        ..Default::default()
                    },
                    site_id: 0,
                    habitat: vec![0.; time.hop],
                },
                SourcePcm {
                    owner: crate::core::stream::loo::OwnerKey {
                        namespace: crate::life::owner::VOICE,
                        id: 999,
                        generation: 0,
                    },
                    request: crate::core::stream::loo::ObservationRequest {
                        hr: true,
                        ..Default::default()
                    },
                    site_id: 0,
                    habitat: vec![0.; time.hop],
                },
            ];
            captured.loo_pcm = scratch
                .iter()
                .map(|s| SourcePcm {
                    owner: s.owner,
                    request: crate::core::stream::loo::ObservationRequest {
                        hr: true,
                        ..Default::default()
                    },
                    site_id: 0,
                    habitat: vec![0.; time.hop],
                })
                .collect();
            for frame in 0..20 {
                let now = frame * time.hop as Tick;
                let commands = if frame == 0 { &batches[..] } else { &[] };
                let actual = captured
                    .render_with_source_pcm(
                        commands,
                        now,
                        &rhythms,
                        &mut scratch,
                        std::iter::empty(),
                        |_, _, _, _| {},
                    )
                    .unwrap();
                let expected = ordinary.render(commands, now, &rhythms).unwrap();
                assert_eq!(actual.habitat, expected.habitat);
                assert_eq!(actual.presentation, expected.presentation);
                let expected_own = own_reference
                    .render(
                        if frame == 0 {
                            std::slice::from_ref(&own)
                        } else {
                            &[]
                        },
                        now,
                        &rhythms,
                    )
                    .unwrap();
                for (a, b) in captured.loo_pcm.iter().zip(&scratch) {
                    assert_eq!(a.habitat, b.habitat);
                }
                assert_eq!(scratch[0].habitat, expected_own.habitat);
                assert!(
                    scratch[1]
                        .habitat
                        .iter()
                        .chain(&scratch[2].habitat)
                        .all(|value| *value == 0.)
                );
            }
        }
    }

    #[test]
    fn owned_fork_preserves_ringing_pending_controls_and_rng_without_other_sources() {
        let time = Timebase {
            fs: 8000.0,
            hop: 32,
        };
        for kind in [BodyKind::Sine, BodyKind::Harmonic, BodyKind::Modal] {
            for onset in [0, 64] {
                let actor = PhonationBatch {
                    motion_clock: None,
                    motion_update: None,
                    body_policy: None,
                    source_id: 2,
                    source_generation: 0,
                    routing: Routing {
                        to_presentation: false,
                        to_habitat: true,
                    },
                    cmds: vec![
                        ToneCmd::On {
                            tone_id: 1,
                            kick: OnsetKick { strength: 1.0 },
                        },
                        ToneCmd::Update {
                            tone_id: 1,
                            at_tick: Some(80),
                            update: ToneUpdate {
                                target_freq_hz: Some(451.0),
                                target_amp: Some(0.14),
                                continuous_drive: Some(0.02),
                            },
                        },
                    ],
                    tones: vec![ToneSpec {
                        #[cfg(feature = "research")]
                        phrase: None,
                        participation_onset: false,
                        tone_id: 1,
                        onset,
                        hold_ticks: Some(256),
                        freq_hz: 337.0,
                        amp: 0.2,
                        smoothing_tau_sec: 0.01,
                        body: BodySnapshot {
                            kind,
                            attack_noise: 0.,
                            amp_scale: 1.0,
                            brightness: 0.4,
                            inharmonic: 0.0,
                            spread: 0.0,
                            unison: 1,
                            motion: 0.1,
                            ratios: Some(std::sync::Arc::from([1.0, 1.7, 2.8])),
                        },
                        render_modulator: RenderModulatorSpec::Unmodulated,
                        adsr: None,
                    }],
                    onsets: Vec::new(),
                };
                let mut other = actor.clone();
                other.source_id = 99;
                other.tones[0].freq_hz = 677.0;
                let mut live = ScheduleRenderer::new(time);
                let mut reference = ScheduleRenderer::new(time);
                let mut owned_reference = ScheduleRenderer::new(time);
                let mut rhythms = MeterState::default();
                for now in [0, 32] {
                    let all = if now == 0 {
                        vec![actor.clone(), other.clone()]
                    } else {
                        Vec::new()
                    };
                    assert_eq!(
                        live.render(&all, now, &rhythms).unwrap().habitat,
                        reference.render(&all, now, &rhythms).unwrap().habitat
                    );
                    owned_reference
                        .render(
                            if now == 0 {
                                std::slice::from_ref(&actor)
                            } else {
                                &[]
                            },
                            now,
                            &rhythms,
                        )
                        .unwrap();
                    for _ in 0..time.hop {
                        rhythms.advance_in_place(1.0 / time.fs);
                    }
                }
                let mut fork = live.fork_source(2);
                let mut absent = live.fork_source(200);
                let mut future_rhythms = rhythms;
                for now in [64, 96, 128] {
                    let result = fork.render(&[], now, &future_rhythms).unwrap();
                    assert_eq!(
                        result.habitat,
                        owned_reference
                            .render(&[], now, &future_rhythms)
                            .unwrap()
                            .habitat
                    );
                    assert!(result.presentation.iter().all(|x| *x == 0.0));
                    assert!(
                        absent
                            .render(&[], now, &future_rhythms)
                            .unwrap()
                            .habitat
                            .iter()
                            .all(|x| *x == 0.0)
                    );
                    for _ in 0..time.hop {
                        future_rhythms.advance_in_place(1.0 / time.fs);
                    }
                }
                // Advancing the fork must not consume live phases, noise, or queued updates.
                for now in [64, 96, 128] {
                    assert_eq!(
                        live.render(&[], now, &rhythms).unwrap().habitat,
                        reference.render(&[], now, &rhythms).unwrap().habitat
                    );
                    for _ in 0..time.hop {
                        rhythms.advance_in_place(1.0 / time.fs);
                    }
                }
            }
        }
    }

    #[test]
    fn update_command_applies_to_tone() {
        let tb = Timebase { fs: 1000.0, hop: 4 };
        let mut renderer = ScheduleRenderer::new(tb);
        let rhythms = MeterState::default();
        let tone_id = 1;
        let batch = PhonationBatch {
            motion_clock: None,
            motion_update: None,
            body_policy: None,
            source_id: 2,
            source_generation: 0,
            routing: crate::scenario::control::Routing::default(),
            cmds: vec![
                ToneCmd::Update {
                    tone_id,
                    at_tick: Some(0),
                    update: ToneUpdate {
                        target_freq_hz: Some(440.0),
                        target_amp: Some(0.25),
                        continuous_drive: None,
                    },
                },
                ToneCmd::On {
                    tone_id,
                    kick: OnsetKick { strength: 1.0 },
                },
            ],
            tones: vec![ToneSpec {
                #[cfg(feature = "research")]
                phrase: None,
                participation_onset: false,
                tone_id,
                onset: 0,
                hold_ticks: Some(8),
                freq_hz: 220.0,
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
                render_modulator: RenderModulatorSpec::Unmodulated,
                adsr: None,
            }],
            onsets: Vec::new(),
        };
        renderer.render(&[batch], 0, &rhythms).unwrap();

        let key = ToneKey {
            source_id: 2,
            tone_id,
            generation: 0,
        };
        let rt = renderer.tones.get(&key).expect("tone");
        assert!((rt.tone.debug_current_freq_hz() - 440.0).abs() < 1e-6);
        assert!((rt.tone.debug_current_amp() - 0.25).abs() < 1e-6);
    }

    #[test]
    fn update_commands_ignore_other_source_generations() {
        let time = Timebase { fs: 8000., hop: 32 };
        let rhythms = MeterState::default();
        for at_tick in [None, Some(96)] {
            for generation in [6, 7, 8] {
                for update in [
                    ToneUpdate {
                        target_freq_hz: Some(220.),
                        target_amp: None,
                        continuous_drive: None,
                    },
                    ToneUpdate {
                        target_freq_hz: None,
                        target_amp: Some(0.05),
                        continuous_drive: None,
                    },
                    ToneUpdate {
                        target_freq_hz: None,
                        target_amp: None,
                        continuous_drive: Some(2.0),
                    },
                ] {
                    let mut renderer = ScheduleRenderer::new(time);
                    let mut reference = ScheduleRenderer::new(time);
                    let mut batch = outcome_batch(BodyKind::Harmonic);
                    batch.tones[0].hold_ticks = Some(8000);
                    let tone_id = batch.tones[0].tone_id;
                    let key = ToneKey {
                        source_id: batch.source_id,
                        tone_id,
                        generation: batch.source_generation,
                    };
                    let initial = renderer
                        .render(std::slice::from_ref(&batch), 0, &rhythms)
                        .unwrap();
                    let baseline = reference
                        .render(std::slice::from_ref(&batch), 0, &rhythms)
                        .unwrap();
                    assert!(initial.habitat.iter().any(|sample| *sample != 0.));
                    assert_eq!(initial.habitat, baseline.habitat);
                    assert_eq!(initial.presentation, baseline.presentation);
                    batch.tones.clear();
                    batch.source_generation = generation;
                    batch.cmds = vec![ToneCmd::Update {
                        tone_id,
                        at_tick,
                        update,
                    }];
                    for now in [32, 64, 96, 128] {
                        let batches = if now == 32 {
                            std::slice::from_ref(&batch)
                        } else {
                            &[]
                        };
                        let actual = renderer.render(batches, now, &rhythms).unwrap();
                        let unchanged = reference.render(&[], now, &rhythms).unwrap();
                        let applied = generation == 7 && now >= at_tick.unwrap_or(32);
                        if applied {
                            assert_ne!(actual.habitat, unchanged.habitat);
                            assert_ne!(actual.presentation, unchanged.presentation);
                        } else {
                            assert_eq!(actual.habitat, unchanged.habitat);
                            assert_eq!(actual.presentation, unchanged.presentation);
                        }
                        let tone = &renderer.tones[&key].tone;
                        assert_eq!(
                            tone.debug_current_freq_hz(),
                            if applied {
                                update.target_freq_hz.unwrap_or(337.)
                            } else {
                                337.
                            }
                        );
                        assert_eq!(
                            tone.debug_current_amp(),
                            if applied {
                                update.target_amp.unwrap_or(0.2)
                            } else {
                                0.2
                            }
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn self_sound_tracking_preserves_mix_and_retires_without_inheriting_old_tails() {
        let tb = Timebase {
            fs: 48_000.0,
            hop: 512,
        };
        let rhythms = MeterState::default();
        for to_habitat in [false, true] {
            let mut tracked = ScheduleRenderer::new(tb);
            let mut observer = AcousticTemporalExpectation::new(48_000).unwrap();
            let mut control = ScheduleRenderer::new(tb);
            let batch = PhonationBatch {
                motion_clock: None,
                motion_update: None,
                body_policy: None,
                source_id: 2,
                source_generation: 0,
                routing: crate::scenario::control::Routing {
                    to_presentation: true,
                    to_habitat,
                },
                cmds: vec![ToneCmd::On {
                    tone_id: 1,
                    kick: OnsetKick { strength: 1.0 },
                }],
                tones: vec![ToneSpec {
                    #[cfg(feature = "research")]
                    phrase: None,
                    participation_onset: false,
                    tone_id: 1,
                    onset: 0,
                    hold_ticks: Some(48_000),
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
                    render_modulator: RenderModulatorSpec::Unmodulated,
                    adsr: None,
                }],
                onsets: Vec::new(),
            };
            for hop in 0..20 {
                let now = hop * 512;
                // Keep the original sound alive after its participant retires.
                let id = if hop < 5 { 2 } else { hop + 10 };
                tracked.prepare_self_sound(std::iter::once((id, 0, 0)), now, &observer);
                let batches = if hop == 0 {
                    std::slice::from_ref(&batch)
                } else {
                    &[]
                };
                let actual = tracked.render(batches, now, &rhythms).unwrap();
                let expected = control.render(batches, now, &rhythms).unwrap();
                assert_eq!(actual.presentation, expected.presentation);
                assert_eq!(actual.habitat, expected.habitat);
                observer.process(now, expected.habitat, |_| {});
                let sound = tracked
                    .self_sound
                    .iter()
                    .flatten()
                    .find(|s| s.source_id == id)
                    .unwrap();
                if hop < 5 {
                    assert_eq!(sound.body, expected.presentation);
                    assert_eq!(sound.habitat, expected.habitat);
                    assert!(sound.history.profile.iter().sum::<f32>() > 0.0);
                } else {
                    assert!(expected.presentation.iter().any(|s| *s != 0.0));
                    assert!(sound.body.iter().all(|s| *s == 0.0));
                    assert_eq!(sound.history.profile, [0.0; 3]);
                }
                assert!(tracked.self_sound.len() <= 2);
            }
        }
    }

    #[test]
    fn update_commands_same_tick_last_wins() {
        let tb = Timebase { fs: 1000.0, hop: 4 };
        let mut renderer = ScheduleRenderer::new(tb);
        let rhythms = MeterState::default();
        let tone_id = 1;
        let batch = PhonationBatch {
            motion_clock: None,
            motion_update: None,
            body_policy: None,
            source_id: 2,
            source_generation: 0,
            routing: crate::scenario::control::Routing::default(),
            cmds: vec![
                ToneCmd::Update {
                    tone_id,
                    at_tick: Some(0),
                    update: ToneUpdate {
                        target_freq_hz: Some(330.0),
                        target_amp: None,
                        continuous_drive: None,
                    },
                },
                ToneCmd::Update {
                    tone_id,
                    at_tick: Some(0),
                    update: ToneUpdate {
                        target_freq_hz: Some(440.0),
                        target_amp: None,
                        continuous_drive: None,
                    },
                },
                ToneCmd::On {
                    tone_id,
                    kick: OnsetKick { strength: 1.0 },
                },
            ],
            tones: vec![ToneSpec {
                #[cfg(feature = "research")]
                phrase: None,
                participation_onset: false,
                tone_id,
                onset: 0,
                hold_ticks: Some(8),
                freq_hz: 220.0,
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
                render_modulator: RenderModulatorSpec::Unmodulated,
                adsr: None,
            }],
            onsets: Vec::new(),
        };
        renderer.render(&[batch], 0, &rhythms).unwrap();

        let key = ToneKey {
            source_id: 2,
            tone_id,
            generation: 0,
        };
        let rt = renderer.tones.get(&key).expect("tone");
        assert!((rt.tone.debug_target_freq_hz() - 440.0).abs() < 1e-6);
    }

    #[test]
    fn shutdown_releases_tones_and_becomes_idle() {
        let tb = Timebase { fs: 1000.0, hop: 8 };
        let mut renderer = ScheduleRenderer::new(tb);
        let rhythms = MeterState::default();
        let tone_id = 1;
        let batch = PhonationBatch {
            motion_clock: None,
            motion_update: None,
            body_policy: None,
            source_id: 1,
            source_generation: 0,
            routing: crate::scenario::control::Routing::default(),
            cmds: vec![ToneCmd::On {
                tone_id,
                kick: OnsetKick { strength: 1.0 },
            }],
            tones: vec![ToneSpec {
                #[cfg(feature = "research")]
                phrase: None,
                participation_onset: false,
                tone_id,
                onset: 0,
                hold_ticks: Some(Tick::MAX),
                freq_hz: 220.0,
                amp: 0.4,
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
                render_modulator: RenderModulatorSpec::Unmodulated,
                adsr: None,
            }],
            onsets: Vec::new(),
        };
        renderer.render(&[batch], 0, &rhythms).unwrap();
        assert!(!renderer.is_idle());
        renderer.shutdown_at(0);
        let done_at = default_release_ticks(tb) + 2;
        renderer.render(&[], done_at, &rhythms).unwrap();
        assert!(renderer.is_idle());
    }

    #[test]
    fn rest_all_tones_generations_and_actual_pcm_on_both_renderers() {
        let tb = Timebase { fs: 8000., hop: 64 };
        let rhythms = MeterState::default();
        for native in [
            false,
            #[cfg(feature = "research")]
            true,
        ] {
            for kind in [BodyKind::Sine, BodyKind::Harmonic, BodyKind::Modal] {
                let mut renderer = ScheduleRenderer::new(tb).with_prototype(native);
                renderer.prepare_rest_sources([(2, 7), (2, 8)].into_iter());
                let batch = outcome_batch(kind);
                let mut second = batch.clone();
                second.source_generation = 8;
                second.cmds[0] = ToneCmd::On {
                    tone_id: 2,
                    kick: OnsetKick { strength: 1. },
                };
                second.tones[0].tone_id = 2;
                second.tones[0].hold_ticks = Some(Tick::MAX);
                let mut third = batch.clone();
                third.cmds[0] = ToneCmd::On {
                    tone_id: 3,
                    kick: OnsetKick { strength: 1. },
                };
                third.tones[0].tone_id = 3;
                third.tones[0].hold_ticks = Some(120);
                let mut sources = [
                    SourcePcm {
                        owner: crate::core::stream::loo::OwnerKey {
                            namespace: crate::life::owner::VOICE,
                            id: 2,
                            generation: 7,
                        },
                        request: crate::core::stream::loo::ObservationRequest {
                            hr: true,
                            ..Default::default()
                        },
                        site_id: 0,
                        habitat: vec![0.; 64],
                    },
                    SourcePcm {
                        owner: crate::core::stream::loo::OwnerKey {
                            namespace: crate::life::owner::VOICE,
                            id: 2,
                            generation: 8,
                        },
                        request: crate::core::stream::loo::ObservationRequest {
                            hr: true,
                            ..Default::default()
                        },
                        site_id: 0,
                        habitat: vec![0.; 64],
                    },
                ];
                renderer
                    .render_with_source_pcm(
                        &[batch, second, third],
                        0,
                        &rhythms,
                        &mut sources,
                        std::iter::empty(),
                        |_, _, _, _| {},
                    )
                    .unwrap();
                assert!(renderer.rest_sources.iter().all(|s| s.quiet_at.is_none()));
                let mut done = None;
                for at in (64..80000).step_by(64) {
                    renderer
                        .render_with_source_pcm(
                            &[],
                            at,
                            &rhythms,
                            &mut sources,
                            std::iter::empty(),
                            |_, _, _, _| {},
                        )
                        .unwrap();
                    assert!(renderer.rest_sources[1].quiet_at.is_none());
                    if let Some(q) = renderer.rest_sources[0].quiet_at {
                        let offset = q.saturating_sub(at).min(64) as usize;
                        assert!(sources[0].habitat[offset..].iter().all(|x| *x == 0.));
                        done = Some(at);
                        break;
                    }
                }
                let done = done.expect("finite generation completes with another held");
                for at in ((done + 64)..(done + 4064)).step_by(64) {
                    renderer
                        .render_with_source_pcm(
                            &[],
                            at,
                            &rhythms,
                            &mut sources,
                            std::iter::empty(),
                            |_, _, _, _| {},
                        )
                        .unwrap();
                    assert!(sources[0].habitat.iter().all(|x| *x == 0.));
                }
                let at = done + 4064;
                let off = PhonationBatch {
                    source_id: 2,
                    source_generation: 8,
                    cmds: vec![ToneCmd::Off {
                        tone_id: 2,
                        off_tick: at,
                    }],
                    ..Default::default()
                };
                renderer.render(&[off], at, &rhythms).unwrap();
                for now in ((at + 64)..(at + 80000)).step_by(64) {
                    renderer.render(&[], now, &rhythms).unwrap();
                    if renderer.rest_sources[1].quiet_at.is_some() {
                        break;
                    }
                }
                assert!(renderer.rest_sources[1].quiet_at.is_some());
                renderer.prepare_rest_sources([(2, 9)].into_iter());
                assert_eq!(renderer.rest_sources.len(), 1);
                assert_eq!(renderer.rest_sources[0].generation, 9);
                assert!(renderer.rest_sources[0].quiet_at.is_none());
            }
        }
    }

    #[test]
    #[cfg(feature = "profile-alloc")]
    fn rest_renderer_warmed_completion_and_storage_allocate_zero() {
        let tb = Timebase { fs: 8000., hop: 64 };
        let rhythms = MeterState::default();
        #[cfg(feature = "research")]
        let mut renderer = ScheduleRenderer::new(tb).with_prototype(true);
        #[cfg(not(feature = "research"))]
        let mut renderer = ScheduleRenderer::new(tb);
        renderer.loo_pcm.push(SourcePcm {
            owner: crate::core::stream::loo::OwnerKey {
                namespace: crate::life::owner::VOICE,
                id: 2,
                generation: 7,
            },
            request: crate::core::stream::loo::ObservationRequest {
                hr: true,
                ..Default::default()
            },
            site_id: 0,
            habitat: vec![0.; tb.hop],
        });
        renderer.prepare_rest_sources([(2, 7)].into_iter());
        renderer
            .render(&[outcome_batch(BodyKind::Modal)], 0, &rhythms)
            .unwrap();
        for at in (64..16000).step_by(64) {
            crate::runtime_profile::begin_allocations();
            renderer.prepare_rest_sources([(2, 7)].into_iter());
            renderer.render(&[], at, &rhythms).unwrap();
            let n = crate::runtime_profile::finish_allocations().unwrap();
            assert_eq!((n.count, n.bytes), (0, 0));
        }
    }
    #[cfg(feature = "profile-alloc")]
    #[test]
    fn flora_render_steady_state_allocates_nothing() {
        use crate::life::flora::Flora;
        use crate::scenario::{FloraSeeding, FloraSpec, FloraTone};
        let time = Timebase {
            fs: 48000.,
            hop: 512,
        };
        let landscape = crate::core::landscape::Landscape::new(
            crate::core::log2space::Log2Space::new(110., 1760., 48),
        );
        for tone in [FloraTone::Sine, FloraTone::Resonant] {
            let mut flora = [Flora::new(
                7,
                FloraSpec {
                    pace: 1.0,
                    amp: 0.2,
                    fade_sec: 0.,
                    tone,
                    residual: true,
                    leave_self_out: true,
                    routing: Routing::default(),
                    ..FloraSpec::default()
                },
                (220., 880.),
                FloraSeeding::Uniform,
                42,
                &landscape,
                time.fs,
                time.hop,
            )];
            let mut renderer = ScheduleRenderer::new(time);
            renderer.loo_pcm.push(SourcePcm {
                owner: crate::core::stream::loo::OwnerKey {
                    namespace: crate::life::owner::FLORA,
                    id: 7,
                    generation: 0,
                },
                request: crate::core::stream::loo::ObservationRequest {
                    hr: true,
                    resource_power: true,
                    level: true,
                    ..Default::default()
                },
                site_id: 0,
                habitat: vec![0.0; time.hop],
            });
            flora[0].advance(&landscape);
            renderer
                .render_with_source_pcm(
                    &[],
                    0,
                    &MeterState::default(),
                    &mut [],
                    flora
                        .iter_mut()
                        .map(|f| f as &mut dyn crate::life::placed::PlacedSource),
                    |_, _, _, _| {},
                )
                .unwrap();
            crate::runtime_profile::begin_allocations();
            for frame in 1..301 {
                flora[0].advance(&landscape);
                renderer
                    .render_with_source_pcm(
                        &[],
                        frame * time.hop as u64,
                        &MeterState::default(),
                        &mut [],
                        flora
                            .iter_mut()
                            .map(|f| f as &mut dyn crate::life::placed::PlacedSource),
                        |_, _, _, _| {},
                    )
                    .unwrap();
            }
            let counts = crate::runtime_profile::finish_allocations().unwrap();
            println!("T37_CAPTURE_ALLOC tone={tone:?} counts={counts:?} hops=300");
            assert_eq!((counts.count, counts.bytes), (0, 0));
        }
    }

    #[test]
    fn untracked_self_sound_skips_history_and_preserves_observer_phase_across_restarts() {
        fn run(filter_non_participating: bool) -> (Vec<usize>, Vec<(u64, u64)>, Vec<u32>) {
            std::thread::spawn(move || {
                let time = Timebase {
                    fs: 48_000.0,
                    hop: 512,
                };
                let mut renderer = ScheduleRenderer::new(time);
                let mut observer = AcousticTemporalExpectation::new(48_000).unwrap();
                let mut tracked_counts = Vec::new();
                let mut phases = Vec::new();
                let mut pcm_bits = Vec::new();

                // Mixed roster: voice 1 (non-part), voice 2 (part), voice 3 (non-part);
                // then voice 1 retires and voice 4 (part) respawns into the recycled slot;
                // then a discontinuity triggers restart_self_histories; then voice 5 (part) spawns.
                let rosters: &[&[(u64, u32, bool)]] = &[
                    &[(1, 0, false), (2, 0, true), (3, 0, false)],
                    &[(1, 0, false), (2, 0, true), (3, 0, false)],
                    &[(2, 0, true), (3, 0, false), (4, 1, true)],
                    &[(2, 0, true), (3, 0, false), (4, 1, true)],
                    &[(2, 0, true), (3, 0, false), (4, 1, true), (5, 0, true)],
                ];
                let mut now = 0u64;
                for (step, roster) in rosters.iter().enumerate() {
                    if step == 3 {
                        now += 4096;
                        observer.align_to(now);
                        renderer.restart_self_histories(&observer, now);
                    }
                    renderer.prepare_self_sound_with_tracking(
                        roster.iter().map(|&(id, generation, is_part)| {
                            (
                                id,
                                generation,
                                0,
                                if filter_non_participating {
                                    is_part
                                } else {
                                    true
                                },
                            )
                        }),
                        now,
                        &observer,
                    );
                    tracked_counts.push(renderer.self_sound.iter().flatten().count());
                    if filter_non_participating {
                        for &(id, generation, is_part) in *roster {
                            assert_eq!(
                                renderer.self_sound_history(id, generation).is_some(),
                                is_part,
                                "step={step} id={id}"
                            );
                        }
                    }
                    for &(id, generation, is_part) in *roster {
                        if is_part {
                            let h = renderer
                                .self_sound_history(id, generation)
                                .expect("participating voice tracked");
                            phases.push(h.external.reference_identity());
                        }
                    }
                    let mut batches = Vec::new();
                    if step == 0 {
                        let mut b = outcome_batch(BodyKind::Harmonic);
                        b.source_id = 1;
                        b.source_generation = 0;
                        b.tones[0].onset = now;
                        b.tones[0].hold_ticks = Some(10_000);
                        batches.push(b);
                    }
                    let frame = renderer
                        .render_with_source_pcm(
                            &batches,
                            now,
                            &MeterState::default(),
                            &mut [],
                            std::iter::empty(),
                            |_, _, _, _| {},
                        )
                        .unwrap();
                    pcm_bits.extend(frame.habitat.iter().map(|x| x.to_bits()));
                    observer.process(now, frame.habitat, |_| {});
                    now += time.hop as u64;
                }
                (tracked_counts, phases, pcm_bits)
            })
            .join()
            .unwrap()
        }

        let (filtered_counts, filtered_phases, filtered_pcm) = run(true);
        let (all_counts, all_phases, all_pcm) = run(false);
        assert_eq!(filtered_counts, vec![1, 1, 2, 2, 3]);
        assert_eq!(all_counts, vec![3, 3, 3, 3, 4]);
        assert_eq!(filtered_phases, all_phases);
        assert_eq!(filtered_pcm, all_pcm);
    }

    #[cfg(feature = "profile-alloc")]
    #[test]
    fn steady_tone_slice_and_self_sound_filtering_allocate_zero() {
        let time = Timebase {
            fs: 48_000.0,
            hop: 512,
        };
        let mut renderer = ScheduleRenderer::new(time);
        let mut observer = AcousticTemporalExpectation::new(48_000).unwrap();
        let mut batches = Vec::new();
        for id in 1..=16u64 {
            let mut b = outcome_batch(BodyKind::Harmonic);
            b.source_id = id;
            b.source_generation = 0;
            b.tones[0].onset = 0;
            b.tones[0].hold_ticks = Some(48_000);
            b.tones[0].freq_hz = 110.0 + id as f32 * 17.0;
            batches.push(b);
        }
        let roster: Vec<(u64, u32, u32, bool)> = (1..=16u64).map(|id| (id, 0, 0, false)).collect();
        // Warm up hop 0 (tone spawning + initial untracked slot table + settle pitch).
        for hop in 0..2u64 {
            let now = hop * time.hop as u64;
            renderer.prepare_self_sound_with_tracking(roster.iter().copied(), now, &observer);
            let hop_batches = if hop == 0 { batches.as_slice() } else { &[] };
            let frame = renderer
                .render_with_source_pcm(
                    hop_batches,
                    now,
                    &MeterState::default(),
                    &mut [],
                    std::iter::empty(),
                    |_, _, _, _| {},
                )
                .unwrap();
            observer.process(now, frame.habitat, |_| {});
        }
        assert_eq!(renderer.self_sound.iter().flatten().count(), 0);
        crate::runtime_profile::begin_allocations();
        for hop in 2..64u64 {
            let now = hop * time.hop as u64;
            renderer.prepare_self_sound_with_tracking(roster.iter().copied(), now, &observer);
            let frame = renderer
                .render_with_source_pcm(
                    &[],
                    now,
                    &MeterState::default(),
                    &mut [],
                    std::iter::empty(),
                    |_, _, _, _| {},
                )
                .unwrap();
            observer.process(now, frame.habitat, |_| {});
        }
        let counts = crate::runtime_profile::finish_allocations().unwrap();
        assert_eq!(
            (counts.count, counts.bytes),
            (0, 0),
            "steady tone slice + untracked self-sound filtering must allocate zero"
        );
    }

    #[cfg(feature = "research")]
    #[test]
    fn tracks_per_tick_refuses_steady_slice_for_research_observers() {
        let time = Timebase {
            fs: 48_000.0,
            hop: 512,
        };
        let mut renderer = ScheduleRenderer::new(time);
        let mut batch = outcome_batch(BodyKind::Harmonic);
        batch.tones[0].onset = 0;
        batch.tones[0].hold_ticks = Some(4000);
        renderer.apply_phonation_batches(&[batch], 0);
        let rt = renderer.tones.values_mut().next().expect("routed tone");
        assert!(!renderer.research.tracks_per_tick(rt, false));
        assert!(!renderer.research.tracks_per_tick(rt, true));

        // Phrase observation on a phrase-bearing tone must require per-tick execution.
        rt.tone.phrase_state.phrase =
            Some(crate::life::phrase_boundary::PhraseTone { reservation: None });
        assert!(!renderer.research.tracks_per_tick(rt, false));
        assert!(renderer.research.tracks_per_tick(rt, true));
        rt.tone.phrase_state.phrase = None;

        // Active harmonic_recorder must require per-tick execution even when observe_phrase is false.
        let (recorder, _rx) =
            crate::temporal_cognition::harmonic_relations::runtime::Recorder::channel();
        renderer.research.harmonic_recorder = Some(recorder);
        assert!(renderer.research.tracks_per_tick(rt, false));
    }
}

#[cfg(test)]
#[path = "reattack_tests.rs"]
mod reattack_tests;
